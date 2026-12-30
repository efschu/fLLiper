"""formhp-pf2b-runner-1108 S1a: the STAGE PLANNER of the prefill stage pipeline
(NF Form B).


THE FORM. A prefill episode (the prefill chain of one prompt / bundle; decode paused, prefill-first) is cut into micro-batches of ``W`` rows (4096
by default) that run through STAGES: every card owns ONE contiguous layer range -- dense, QSA attention or GDN, and the KV / GDN state of those
layers during the episode -- and is the MoE SENDER of its layers (tokens to the expert owners, Form B unchanged: every card still owns its experts
for ALL layers). Micro-batch n runs on stage k + 1 while n + 1 runs on stage k; inside a stage two micro-batches alternate at layer granularity
(the wavefront of formhp_pf_overlap: n + 1 computes layer l's dense while n is at the expert owners). The pipeline spans the scheduler passes of
the episode (sglang PP slot ring: pass p + 1 starts on stage 0 while stages 1 / 2 still run pass p; only the episode's last pass waits).

THIS MODULE prices that form per episode and says which cut, width and depth the runner would take -- from measured per-layer rates per card and
layer family (attnbench 07./08.11. as seeds, the boot's own FORMHP-PREFILLCLOCK for the 5090's expert share). It reuses the flip planner's exact
flow shop (``pdflip.p_chunk_policy.makespan_ms``: stage s starts micro-batch i at max(own finish of i - 1, stage s - 1's finish of i), stage 0
waits for the last stage of i - max_inflight) and its layer layout (``pdflip.p_layer_split.hybrid_families``). New here, Form B specific: a stage's
time per micro-batch is the dense of ITS range (QSA priced with the prefix it attends to) PLUS the card's share as an expert OWNER (every card
computes its own experts for every micro-batch, whichever stage sent the rows) -- the busiest card sets the pace.

VRAM (``vram``): a 3080 stage needs its range's dense weights + transients + QSA prefix staging + GDN state + the multi-sender exchange areas. It
takes them by a PLACE SWAP for the episode only (its coldest experts go P2P to the 5090, whose prefill room shrinks from ~12 GiB to ~4.5 GiB with
4096-row micro-batches; the 5090 sends the range's dense weights back): nothing over the uplink, nothing cold, nothing reserved outside the prefill.
The plan line 1 GB free per card is a PLAN target here, the user reserve is deducted.

STATE: the runner runs only when its gate is active (formhp_pf2b_gate: selftest); the line names the gate state (``runner=``). Switches:
``FLLIPER_FORMHP_PF2B_STAGES`` (default ON: price + line), ``FLLIPER_FORMHP_PF2B_RUNNER`` (default ON once the runner exists; today it only names
itself in the line), ``FLLIPER_FORMHP_PF2B_STAGE_ORDER`` (unset = the planner searches every order of the five cards, ``stage_order()``; ``v100a,5090,3080a,3080b`` fixes the S2 form: V100 in
fp16 with the 1Cat kernels; the V100 seats of a Form B world answer the host only for cards NAMED by this list, ``..._STAGE_CARDS`` or ``..._FORCE_CARDS``). No bit-equality / determinism acceptance.

V100 QSA (Teil 1c, 09.11.): a V100 range may hold QSA layers; they are PRICED (measured v100graph rates,
the fp16 KV hold, the KV_IN buffer, the RoPE table, the select workspace, KV_OUT / KV_IN over the link of every non-5090 card), not excluded by their rate.
They are excluded ONLY for correctness (``no_qsa_reasons``): the card does not REPORT the capability (``set_qsa_capable``; no report = not capable),
the request ends beyond the staged-YaRN stage-1 limit (``set_rope_stage1_limit``), or the episode is not known to be text-only (``plan(v100_qsa=)``:
False = image / mRoPE positions, None = not told). ``FLLIPER_FORMHP_PF2B_V100_QSA`` (default ON) is the emergency switch.

FIVE CARDS (pf2b5k-1110, architect's Ae1-Ae5; PF2b is a layer-split pipeline over X = 5 cards, only for big prefills, per
episode VRAM -> VRAM moved and back, the decode stays as it is; never without a balance over ALL cards). The planner only READS its inputs and prices:
Ae1 ``note_owner``: the measured owner share of ANY card (FORMHP-PFSEAT-FIT, side thread) replaces its seed; Ae2 ``Offer``: free / ceiling / lend path per card are what the
Hauptverteiler offers (``formhp_pf2b_book.offers``), the seeds only without a reading; Ae3 the 5090's dense credit only when the executor reports it releases the dense copies
(``set_exec_releases_dense``; else 0, ``why=executor_copies``); Ae4 transports per link, and (a) stage-boundary activations, (b) owner / EP hidden states, (c) weights per episode
kept apart per card (``traffic_parts``); Ae5 the chains with and without v100a / v100b / both are checked and the best by the wall is taken (``StagePlan.chains``; no fixed
STAGE_ORDER needed); ``owner_follow`` (a V100 stage card hands its own experts of the other stages' layers to those stages' cards) is a priced planner option, chosen only when the
executor can do it. The plan line (``pf2b5k_text``) names chains checked, chosen subset, owner_src, offer, xfer_ms, traffic, owner_follow, host_dense_credit.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import itertools
import logging
import math
import os
import sys
import threading
import types
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-STAGES"
ENV = "FLLIPER_FORMHP_PF2B_STAGES"
RUNNER_ENV = "FLLIPER_FORMHP_PF2B_RUNNER"
ORDER_ENV = "FLLIPER_FORMHP_PF2B_STAGE_ORDER"
#: the JSON files of the V100's graph bench, comma list; measured rates replace the estimate
V100_GRAPH_ENV = "FLLIPER_FORMHP_PF2B_V100_GRAPH_JSON"
#: formhp-pf2b-cardrates-1202 (478): the measurement files of the cards, comma list of files or directories (a directory = its *.json, sorted): the bench tool's own
#: output (pdflip/tools/attnbench.py: one JSON, ``layers[label]``) or a ``PF2B-V100GRAPH`` file. A row read from a file replaces the built-in row of that label.
RATES_ENV = "FLLIPER_FORMHP_PF2B_RATES_JSON"
EFFECT_NAME = "pf2b-stages"

LAYERS = 48
FULL_ATTENTION_INTERVAL = 4
#: the reference width the per-1k-prefix QSA coefficient is measured at
REF_W = 4096
#: micro-batch widths the planner tries (multiples of 64: FLA chunk / GDN hand-over; 2048 = one exchange sub-chunk)
WIDTHS = (2048, 4096, 8192)
#: micro-batches in flight per stage (the wavefront inside a stage) -> the flow shop's max_inflight = IN_FLIGHT x stages
IN_FLIGHT = 2
#: the pipeline must beat the PF2a price (all dense on the 5090, partners overlapped) by this much, else the episode runs as today
MIN_GAIN = 0.10
#: HC streams at a stage boundary: [T, 4H] bf16 (qwen4_exp.py:3201-3208 applies the pending combine at the stage's last layer)
HC_ROW_BYTES = 4 * 2560 * 2
#: bf16 dense weights per layer (GDN 148 MiB, QSA 135 MiB)
GDN_W_MIB = 148.0
QSA_W_MIB = 135.0
#: 3080 stage transients per row of the micro-batch computing (dense only; the MoE scratch is the owner's, booked today) -- MEASUREMENT GAP M-B
TRANSIENT_MIB_PER_ROW = 0.25
#: persistent per row and micro-batch in flight (HC stream + residual + PLE), schichtprefill-entwurf-1031 §3
PERSIST_MIB_PER_ROW = 0.03
#: the 5090's own prefill room per row of the computing range (measured 0.90 MiB/row, schichtprefill-entwurf-1031 §3)
HOST_TRANSIENT_MIB_PER_ROW = 0.90
#: QSA prefix staging per layer and prefix token (230v7t: attn_stage_mib 671 for 12 layers at a 30656 prefix = 1.87 KiB), ring of 2 layers
STAGE_KIB_PER_PREFIX_TOKEN = 1.87
STAGE_RING_LAYERS = 2
#: pf2b-prefill-1111 part 2: the CUDA stage's OWN RoPE cache per QSA layer and prefix token (fp32 cos|sin, rotary_dim 128 = head_dim 256 x
#: partial_rotary_factor 0.5 of the Qwen3.5/Qwen4Exp family). The swap does not bring it (derivable, formhp_pf2b_shells.is_derivable_rope_buffer);
#: the ARM fills the lazy reserve to max_ctx (formhp_pf2b_stagesvc._ensure_stage_rope), so the episode's ask must carry it. The V100's RoPE
#: table is priced in v100_qsa_items instead (its own layout).
STAGE_ROPE_BYTES_PER_TOKEN = 4 * 128


#: per-CARD RoPE publication notes: card label -> the ``unfilled_cpu_published`` value that CARD's own process
#: (its TP rank) really got from the driver. The host process only ever sees its OWN reservation (the 5090, TP rank 0),
#: so the host-side reading must not be used to price the 3080 stage cards (review A2, review 11.11.).
_ROPE_CPU_NOTES: Dict[str, bool] = {}


def note_rope_unfilled_cpu(card: str, flag: Optional[bool]) -> None:
    """Publish what the reservation on ``card`` really got (the card's own ``lazy_cos_sin_cache.unfilled_cpu_published`` value, carried in the
    LEND / peer answer). ``None`` deletes the entry. Callers: the later peer-publish step; until it lands, no foreign card has a note and its
    rows are booked in full (the OOM-safe direction)."""
    with _LIVE_LOCK:
        if flag is None:
            _ROPE_CPU_NOTES.pop(str(card), None)
        else:
            _ROPE_CPU_NOTES[str(card)] = bool(flag)


def rope_unfilled_cpu_of(card: str) -> Optional[bool]:
    """The published note of ``card``; ``None`` = no note published for it."""
    with _LIVE_LOCK:
        return _ROPE_CPU_NOTES.get(str(card))


def rope_resident_rows(prefix_end: float, card: Optional[str] = None) -> float:
    """pf2b-prefill-1111 part 2 review A2 (review 11.11.): the VRAM-resident rows of the stage's RoPE fill -- only they are booked. Under ropeuvm2
    (lazy_cos_sin_cache.prefer_cpu_from_row, default ON) the unfilled tail [lazy_chunk_rows, max_ctx) is PREFERRED_LOCATION=CPU: the ARM fill writes
    it through the ACCESSED_BY mapping into HOST RAM (read remote over PCIe), so it costs the card no VRAM. Only the first chunk every request touches
    stays resident. With the advice off (FLLIPER_ROPE_LAZY_UNFILLED_CPU=0) or REFUSED by the driver at the boot's reservation (``unfilled_cpu`` False, published by
    ``lazy_cos_sin_cache.unfilled_cpu_published``) the whole fill populates in VRAM -> the full prefix end is resident.
    Review A2 follow-up (11.11.): WHICH publication counts depends on the card being priced. ``card`` None or the host card (HOST_CARD, the 5090):
    the host process IS that process, its local ``unfilled_cpu_published`` is the right source -- unchanged behaviour. Any other card (the 3080
    stages, TP rank 1/2 with their OWN reservation): only that card's own note in ``_ROPE_CPU_NOTES`` counts -- True -> the chunk; no note or False
    -> the full prefix end (book more, never less: the OOM-safe direction). Until the peer-publish step calls ``note_rope_unfilled_cpu``, no foreign
    card has a note, so the stage cards are booked in full -- intended, not a gap."""
    if str(os.environ.get("FLLIPER_ROPE_LAZY_UNFILLED_CPU", "1") or "1").strip().lower() in ("0", "false", "off", "no"):
        return float(prefix_end)
    from flliper.srt.layers.rotary_embedding.lazy_cos_sin_cache import lazy_cache_enabled, lazy_chunk_rows

    if not lazy_cache_enabled():  # a plain (non-lazy) cache grows in VRAM over the whole length
        return float(prefix_end)
    if card is None or str(card) == HOST_CARD:
        # review R7 (11.11.): the env says what was ASKED; the boot's reservation says what the driver GAVE (``unfilled_cpu`` of every managed cache). A refused
        # advice puts the whole fill in VRAM -> the full prefix end is resident. None (nothing published) keeps the configured expectation.
        from flliper.srt.layers.rotary_embedding.lazy_cos_sin_cache import unfilled_cpu_published

        if unfilled_cpu_published() is False:
            return float(prefix_end)
        return min(float(prefix_end), float(lazy_chunk_rows()))
    if rope_unfilled_cpu_of(str(card)) is True:
        return min(float(prefix_end), float(lazy_chunk_rows()))
    return float(prefix_end)


#: GDN state per layer and sequence: 48 v-heads x 128 x 128 x fp32 + conv
GDN_STATE_MIB = 3.06
#: one exchange request slot at 2048 rows (formhp_exchange req_chunk_bytes, 230v7t geometry), depth 2 per foreign sender
REQ_SLOT_MIB = 10.65
EXCHANGE_DEPTH = 2
#: the 5090's prefill room today (CHUNK-ROOM give, plan-5k PF2 (b)): the budget the swapped 3080 experts and the 5090's own room share.
#: formhp-pf2b-hostroom-1202 (474): the START value only -- the planner reads :func:`host_room_mib` (the household's reading of the host card, else the
#: figure of this process' boot plan). 11959 was 85 % of an arena of 14 069 MiB; the arena of 02.12. is "slots_per_layer=134 (arena 14790.0 MiB mapped"
#: -> "room ceiling 12572 MiB" (Z1E95 b0af01828f) -- 613 MiB the planner did not count, and a number that belongs to one card.
HOST_ROOM_MIB = 11959.0
HOST_ROOM_ENV = "FLLIPER_FORMHP_PF2B_HOST_ROOM_DERIVED"
#: the lend rule of the host arena (formhp_chunk_fit.room_ceiling_bytes; the same switches, read the same way)
_ROOM_MAX_ARENA_FRAC = 0.25
_HOST_ROOM: Dict[str, Any] = {"boot": None, "why": "", "tried": False, "said": set()}


def host_room_derived_on() -> bool:
    """``FLLIPER_FORMHP_PF2B_HOST_ROOM_DERIVED`` (default ON): the host card's room comes from the card (household / boot plan); 0 = ``HOST_ROOM_MIB``."""
    return str(os.environ.get(HOST_ROOM_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _room_env(name: str, default: Any) -> Any:
    try:
        from flliper.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 -- the env layer is not up: the variable itself
        v = os.environ.get(name, "")
        if isinstance(default, bool):
            return default if str(v).strip() == "" else str(v).strip().lower() not in ("0", "false", "no", "off")
        try:
            return float(v or default)
        except ValueError:
            return default


def room_ceiling_rule(mapped: int, keep_of: Callable[[int], int]) -> int:
    """The bytes of host expert slots a room may take of an arena of ``mapped`` bytes -- formhp_chunk_fit.room_ceiling_bytes' rule as arithmetic
    (FLLIPER_FORMHP_ROOM_LEND_PCT % of the boot arena, FLLIPER_FORMHP_ROOM_KEEP_SLOTS slots kept per layer, never below the old 25 % cap; that cap
    alone with FLLIPER_FORMHP_ROOM_ADAPTIVE_CAP=0). ``keep_of(k)`` = the bytes of k slots of every layer. The test pins the two against each other."""
    mapped = int(mapped)
    old = int(_ROOM_MAX_ARENA_FRAC * mapped)
    if not bool(_room_env("FLLIPER_FORMHP_ROOM_ADAPTIVE_CAP", True)):
        return old
    pct = float(_room_env("FLLIPER_FORMHP_ROOM_LEND_PCT", 85.0))
    keep_k = int(float(_room_env("FLLIPER_FORMHP_ROOM_KEEP_SLOTS", 8.0)))
    try:
        keep = int(keep_of(max(0, keep_k)))
    except Exception:  # noqa: BLE001
        keep = 0
    return max(old, min(int(max(0.0, min(100.0, pct)) / 100.0 * mapped), mapped - keep))


def note_host_room_boot(mib: float, why: str = "") -> None:
    """(474) The host card's room as THIS process' boot plan gives it (formhp_pf2b_bootspec.host_room_from_boot) -- the same number in every rank
    process, at any time: what the boot's nominal episode is planned with."""
    v = float(mib)
    if v > 0.0 and math.isfinite(v):
        _HOST_ROOM.update(boot=v, why=str(why))


def _host_room_boot() -> Optional[float]:
    if _HOST_ROOM["boot"] is None and not _HOST_ROOM["tried"]:
        try:
            from flliper.srt import formhp_pf2b_bootspec as _bs

            got = _bs.host_room_from_boot()
            if got is not None:
                note_host_room_boot(got[0], got[1])
                logger.info("%s host room %.0f MiB from the boot plan (%s) -- the start value was %.0f MiB (%s=0 = that value; formhp-pf2b-hostroom-1202)",
                            MARK, float(got[0]), got[1], HOST_ROOM_MIB, HOST_ROOM_ENV)
            else:
                _HOST_ROOM["tried"] = True      # no boot plan in this process (a tool, a test): the start value, not asked again
        except Exception as exc:  # noqa: BLE001 -- named once; the start value
            _HOST_ROOM["tried"] = True
            logger.warning("%s host room not read from the boot plan (%s: %s): the start value %.0f MiB", MARK, type(exc).__name__, str(exc)[:120], HOST_ROOM_MIB)
    return _HOST_ROOM["boot"]


def _host_room_live() -> Optional[float]:
    """(474) The host card's room ceiling as its household measured it (``snapshot.room_ceiling_mib``), MiB; None without a household / a reading."""
    try:
        from flliper.srt import formhp_pf2b_book as _pb

        return _pb.host_room()
    except Exception:  # noqa: BLE001 -- no household: the boot figure
        return None


def host_room_mib() -> Tuple[float, str]:
    """(474) (MiB, source) of the host card's room for THIS planning call. A planning event of the running server (the gate read the household: the
    call carries offers) -> the household's reading of the host card, taken once at the call's start; the boot's nominal episode and every call
    without offers -> the boot plan's figure (every rank process computes the same); neither -> the start value. Never raises."""
    if not host_room_derived_on():
        return float(HOST_ROOM_MIB), "start value (switch off)"
    v = getattr(_CTX, "host_room", None)
    if v is not None and float(v) > 0.0:
        k = ("household", int(float(v)) // 64)
        if k not in _HOST_ROOM["said"]:          # once per figure (64 MiB steps): the search asks thousands of times
            _HOST_ROOM["said"].add(k)
            bb = _host_room_boot()
            logger.info("%s host room %.0f MiB from the household of the host card (its room ceiling at this planning event); the boot plan says %s, the start "
                        "value was %.0f MiB (formhp-pf2b-hostroom-1202)", MARK, float(v), "-" if bb is None else f"{float(bb):.0f} MiB", HOST_ROOM_MIB)
        return float(v), "household"
    b = _host_room_boot()
    if b is not None:
        return float(b), "boot plan"
    return float(HOST_ROOM_MIB), "start value"
#: a 3080 may swap at most this share of its expert space (the decode keeps its residents after the episode; the swap returns them)
SWAP_CEILING_FRAC = 0.30
#: cards that can swap experts with the 5090 over P2P (the V100 sit behind another driver: no P2P; a V100 stage lives in its own free VRAM)
from flliper.srt.formhp_pf2b_program import PARTNER_CARDS as _PARTNER_CARDS  # noqa: E402 -- formhp-pf2b-world-1121: the world's CUDA partners (was the 3080 pair by name)

SWAP_CARDS = _PARTNER_CARDS
#: home mirror per QSA layer of a stage segment (formhp_pf2b_mirror): episode cells + indexer keys
MIRROR_CELL_BYTES = 1088
MIRROR_KEY_BYTES = 64
#: plan line (1 GB free per card is a PLAN target; at run time only near-OOM is hard)
PLAN_LINE_MIB = 1024.0
#: Soll the line judges the priced tok/s against (order 08.11.: clearly above 5000; plan 5k: >= 9000 from 12k on)
SOLL = ((12288, 5000.0), (1 << 60, 9000.0))


@dataclasses.dataclass(frozen=True)
class CardRates:
    """Per-layer rates of one card, ms, CUDA events (attnbench: kernels only, no Python). ``gdn`` / ``qsa0`` = ((width, ms), ...) of one GDN /
    one prefix-free QSA layer incl. the dense part (HC, shared, router); ``qsa_per_1k`` = ms of one QSA layer per 1k prefix tokens at ``REF_W``
    rows (scales with the rows); ``moe_ms_per_row`` = the card's expert work as an OWNER per micro-batch row (all layers); ``expert_mib`` = its
    expert space (the swap ceiling); ``free_mib`` = VRAM above the plan line without a swap."""

    name: str
    gdn: Tuple[Tuple[int, float], ...]
    qsa0: Tuple[Tuple[int, float], ...]
    qsa_per_1k: float
    moe_ms_per_row: float
    link_gbps: float
    dense_ok: bool = True
    expert_mib: float = 0.0
    free_mib: float = 0.0
    src: str = "S"
    #: which QSA measurement the qsa0 rows are: "bench9" = the graph bench's 9 parts (no qk_norm_rope / idx.q_norm_rope / kv_append / gate), "stage" =
    #: the device test's full per-layer stage time (same JSON format, key ``qsa_rate``); only meaningful for a V100 (named in the plan line)
    qsa_rate: str = "bench9"
    #: pf2b5k-1110 (Ae1): where ``moe_ms_per_row`` comes from -- "seed" (a start value) or "live" (``note_owner`` / ``note_round``: this boot's own measurement)
    owner_src: str = "seed"

    def layer_ms(self, attention: bool, m: int, prefix: int) -> float:
        if attention:
            return _interp(self.qsa0, m) + self.qsa_per_1k * (float(m) / REF_W) * (float(prefix) / 1000.0)
        return _interp(self.gdn, m)


def _interp(points: Sequence[Tuple[int, float]], m: int) -> float:
    """Piecewise linear in the width, proportional beyond the ends (a GEMM-bound layer scales with the rows)."""
    pts = sorted((int(a), float(b)) for a, b in points)
    if not pts:
        return 0.0
    if m <= pts[0][0]:
        return pts[0][1] * float(m) / float(pts[0][0])
    if m >= pts[-1][0]:
        return pts[-1][1] * float(m) / float(pts[-1][0])
    for (m0, f0), (m1, f1) in zip(pts, pts[1:]):
        if m0 <= m <= m1:
            return f0 + (f1 - f0) * (m - m0) / float(m1 - m0)
    return pts[-1][1]


# SEED rates (S): attnbench-20261107.json (5090 / 3080, tree kernels, prefix 32768 vs prefix-free; 3080 QSA with the 32/8/2 override where it is
# faster) and attnbench-20261108.json (V100, 1Cat-vLLM 1.5.2 wheel kernels fp16 + eager conv/norm/HC = upper bound). QSA per 1k prefix =
# (QSA_P32k - QSA_0) / 32.768 at 4096 rows. MoE per row: 5090 = (host_tier 373 + cold_compute 158 + convert 35) / 13440 (230v7t, chunks >= 12k,
# n = 13, live-updated by note_round); 3080 = PFPY resident ~55 ms per 4096; V100 = the arrival sum (pfcollect, an upper bound: fixed latency).
SEED: Dict[str, CardRates] = {
    "5090": CardRates("5090", gdn=((2048, 3.24), (4096, 5.44), (8192, 10.07), (16384, 19.8)),
                      qsa0=((2048, 3.46), (4096, 7.02), (8192, 14.72), (16384, 30.86)),
                      qsa_per_1k=(13.04 - 7.02) / 32.768, moe_ms_per_row=566.0 / 13440.0, link_gbps=20.45, expert_mib=0.0),
    "3080a": CardRates("3080a", gdn=((2048, 6.99), (4096, 12.35), (8192, 24.70), (16384, 50.4)),
                       qsa0=((2048, 7.59), (4096, 18.54), (8192, 40.12), (16384, 87.6)),
                       qsa_per_1k=(57.66 - 18.54) / 32.768, moe_ms_per_row=55.0 / 4096.0, link_gbps=20.45, expert_mib=18980.0),
    "3080b": CardRates("3080b", gdn=((2048, 7.34), (4096, 12.91), (8192, 25.9), (16384, 54.1)),
                       qsa0=((2048, 7.95), (4096, 19.20), (8192, 41.5), (16384, 92.0)),
                       qsa_per_1k=(58.73 - 19.20) / 32.768, moe_ms_per_row=55.0 / 4096.0, link_gbps=20.45, expert_mib=18980.0),
    # V100 (the V100 run under CUDA GRAPHS, never eager; fp16 with the 1Cat kernels). MEASURED rates (src "G"): the serial graph
    # bench of 08.11. (+ v100b.json, prefix 32768, graph_ms): GDN layer v100a
    # 8.20 / 16.22 / 33.11 ms, v100b 8.39 / 16.47 / 33.27 ms at 2048 / 4096 / 8192 rows (planner
    # P2: the measurement replaces the estimate in the seed for good; a later measurement -- V100_GRAPH_ENV -- keeps replacing it). QSA: the bench ran at
    # prefix 32768, so its graph time is NOT prefix-free; the seed stores the PREFIX-FREE base  qsa0(m) = graph(m) - qsa_per_1k * (m / REF_W) * 32.768
    # (design v100-attention-pf2b-design-1109 §5.1): v100a graph 29.549 / 53.837 / 103.616 -> 27.85 / 50.45 / 96.84 (qsa_per_1k 0.10345), v100b graph
    # 29.559 / 53.792 / 107.753 -> 28.11 / 50.89 / 101.95 (qsa_per_1k 0.08850). qsa_per_1k = (QSA_P32k - QSA_0) / 32.768 of the earlier attnbench rows.
    # MEASUREMENT GAP (named, not guessed): the bench QSA has 9 parts -- it lacks qsa.qk_norm_rope, idx.q_norm_rope, qsa.kv_append and qsa.gate; the
    # device test's per-layer stage time (same JSON format, "qsa_rate": "stage") replaces it; until then the line says qsa_rate=bench9.
    "v100a": CardRates("v100a", gdn=((2048, 8.20), (4096, 16.22), (8192, 33.11)),
                       qsa0=((2048, 27.85), (4096, 50.45), (8192, 96.84)),
                       qsa_per_1k=(115.47 - 112.08) / 32.768, moe_ms_per_row=230.0 / 4096.0, link_gbps=11.1, expert_mib=11860.0,
                       src="G", qsa_rate="bench9"),
    "v100b": CardRates("v100b", gdn=((2048, 8.39), (4096, 16.47), (8192, 33.27)),
                       qsa0=((2048, 28.11), (4096, 50.89), (8192, 101.95)),
                       qsa_per_1k=(115.6 - 112.7) / 32.768, moe_ms_per_row=170.0 / 4096.0, link_gbps=3.3, expert_mib=3500.0,
                       src="G", qsa_rate="bench9"),
}
# formhp-v100vramask-1110: the V100 rows carry NO free figure here any more
# (they had the static seeds 3258 / 10475 MiB -- room that does not exist: measured free ~1047 MiB). ``rates()`` fills ``free_mib`` from the household at the planning event
# (the seat's fresh NVML measurement, ``_v100_free``) or leaves the card out of the plan, named.
#: FIVE stages, one per card; the order is searched (``stage_order`` = None) unless the switch fixes it
#: formhp-pf2b-world-1121: ONE stage per card of the WORLD the launch describes (formhp_pf2b_program.world_from_env) --
#: the names below are DERIVED, in rank order. ``CARDS5`` keeps its name for its importers; on today's rig it is the five cards it always was.
from flliper.srt.formhp_pf2b_program import WORLD as _WORLD  # noqa: E402 -- a dependency-free module (the lean V100 hull imports it too)

CARDS = tuple(name for name, _ext in _WORLD)
CARDS5 = CARDS
DEFAULT_ORDER = CARDS5
#: the V100 cards (BAR1 behind the second driver: hand-offs pay the BAR1 fixed latency) -- the world's EXTERNAL cards
V100_CARDS = frozenset(name for name, ext in _WORLD if ext)
#: the CUDA cards: they run QSA with the model's own kernels today -- always capable
CUDA_CARDS = frozenset(name for name, ext in _WORLD if not ext)
#: the card that owns the full home pools: KV_OUT / KV_IN of a QSA layer cross the link on every OTHER card (planner P1, 09.11.: uniform physics)
HOST_CARD = CARDS[0]
#: ---- V100 QSA is PRICED, not excluded (design v100-attention-pf2b-design-1109 §5; the attention layers of the prefill also run on the V100).
#: Only CORRECTNESS conditions exclude (``no_qsa_reasons``): the card does not report the capability, the request ends beyond the staged-YaRN stage-1
#: limit, the episode has image / mRoPE positions or is not KNOWN to be text-only. Everything else is a cost below.
V100_QSA_ENV = "FLLIPER_FORMHP_PF2B_V100_QSA"
#: formhp-pf2b-yarnstage-1130 (406) step 4: a V100's QSA layers compute the RoPE of a staged-YaRN stage >= 2 from the host's angles (the ARM's -17 / -18
#: cells; formhp_pf2b_compute_1cat.stage_rope). Default ON; 0 = as before (403): no V100 QSA for a request of a stage >= 2.
V100_YARN_ENV = "FLLIPER_FORMHP_PF2B_V100_YARN"
#: the V100 stage's KV geometry (formhp_pf2b_compute_1cat.G: hkv, head_dim, idx_dim, idx_ratio, kv_page; the stage module imports no flliper, so the numbers are
#: repeated here and ``test_constants_match_stage_module`` compares them with the module)
V100_KV_HKV, V100_KV_HEAD_DIM, V100_IDX_DIM, V100_IDX_RATIO, V100_KV_PAGE = 2, 256, 128, 4, 64
#: what a V100 QSA layer holds PER TOKEN of ONE request's prefix end, page rounding aside: fp16 K+V (2 kv heads x head_dim 256 x 2 B, K and V) + one fp16
#: indexer key (128 x 2 B) per 4 tokens (formhp_pf2b_compute_1cat pools: fp16, not the host's fp8 / int8 cells). The hold itself is :func:`v100_kv_hold_bytes`
#: (pages, per request, x max_reqs); this is its asymptote, named in the ON line.
V100_QSA_KV_BYTES = 2 * V100_KV_HKV * V100_KV_HEAD_DIM * 2 + V100_IDX_DIM * 2 // V100_IDX_RATIO          # 2112
#: the KV_IN receive buffer per token of the cached PREFIX at the episode start and QSA layer: K and V int8_g64 (2 x 528 B) + the indexer key (128 x 2 B / 4)
V100_QSA_KVIN_BYTES = 2 * 528 + 128 * 2 // 4                # 1120
#: the RoPE table (cos | sin, 64 fp32 per position of max_seq), allocated per EPISODE in the quiet window, never at boot
V100_ROPE_BYTES = 64 * 4                                    # 256 per token
#: qsa_select_paged_tokens' logits workspace (its _LOGITS_WORKSPACE_BYTES ceiling), once per card with QSA
V100_SELECT_MIB = 128.0
#: KV_OUT (per micro-batch) / KV_IN (once per episode, the cached prefix) bytes of ONE row and QSA layer on the wire: K + V int8_g64 + the indexer key
KV_WIRE_BYTES = V100_QSA_KVIN_BYTES
#: staged YaRN (stage 1 = the original context): a V100 has no YaRN port -- QSA on it only while the request's end <= this (None = no staged YaRN: no bound)
ROPE_STAGE1_DEFAULT = 262144
#: the bench's prefix the QSA graph time was measured at (JSON key ``prefix`` overrides)
V100_GRAPH_PREFIX = 32768
#: capability = a FACT of the card (planner P3): a V100 carries QSA only when it REPORTS it (``set_qsa_capable``, the V100 handshake's
#: ``pf2b_stage_info.qsa == 1``); no report -> not capable -> no QSA there, named once per boot. Default: the CUDA cards only.
QSA_CAPABLE: frozenset = CUDA_CARDS
_ROPE_STAGE1: Optional[int] = ROPE_STAGE1_DEFAULT

#: end2-v3 review P10: the cards taken out of PF2b after ERROR_LIMIT ERRORs this boot (card -> why). ONE immutable mapping that
#: :func:`set_pf2b_excluded` REPLACES atomically (a rebind: the writer is the host's side job J, the readers -- this planner on the scheduler thread and
#: ``formhp_pf2b_exec``'s ``_excluded_check`` -- take the same object); never mutated in place.
_PF2B_EXCLUDED: Mapping[str, str] = types.MappingProxyType({})


def pf2b_excluded() -> Mapping[str, str]:
    """The excluded cards now (the one mapping planner and exec both read)."""
    return _PF2B_EXCLUDED


def set_pf2b_excluded(cards: Optional[Mapping[str, str]]) -> Mapping[str, str]:
    """Replace the set of cards out of PF2b in ONE assignment (a new immutable mapping; ``None`` / empty clears it) and name it (one EXCLUDED line when
    the set changed). A V100 in it gets no stage from :func:`plan` any more; a TP card (5090 / 3080) in it makes ``formhp_pf2b_exec`` refuse every
    episode by name (such a card owns a region in each episode: ``pf2b=off``). Decode is untouched. -> the new mapping."""
    global _PF2B_EXCLUDED
    new = types.MappingProxyType({str(c): str(w) for c, w in dict(cards or {}).items()})
    old, _PF2B_EXCLUDED = _PF2B_EXCLUDED, new
    if dict(old) != dict(new):
        logger.error("%s EXCLUDED cards=%s (was %s): %s", MARK, ",".join(f"{c}({w})" for c, w in sorted(new.items())) or "-",
                     ",".join(sorted(old)) or "-",
                     "no stage on these V100 cards; a TP card in the set = pf2b=off (every episode refused by name); decode untouched")
    return new


#: pf2bplan-1110: cards that run NO stage service in this boot (card -> why; a V100 whose handshake lacks ``pf2b_stage`` = 1, set by
#: ``formhp_pf2b_qsa.refresh_capability`` before every plan). Such a card gets no stage -- every plan that named it was refused by ``exec._v100_check``
#: ("v100 peer without stage") after the household had been asked, and with ``require_all`` one such card made the whole five-card search the only
#: search (Boot 0512). It stays an EXPERT OWNER in the price (``rs`` keeps it), only the chain loses it. ONE immutable
#: mapping, replaced in one assignment like ``_PF2B_EXCLUDED``.
_NO_STAGE: Mapping[str, str] = types.MappingProxyType({})


def no_stage_cards() -> Mapping[str, str]:
    return _NO_STAGE


def set_no_stage_cards(cards: Optional[Mapping[str, str]]) -> Mapping[str, str]:
    """Replace the set of cards without a stage service (``None`` / empty clears it); one STAGE-CARDS line when it changed. -> the new mapping."""
    global _NO_STAGE
    new = types.MappingProxyType({str(c): str(w) for c, w in dict(cards or {}).items() if str(c) != HOST_CARD})
    old, _NO_STAGE = _NO_STAGE, new
    if dict(old) != dict(new):
        logger.info("%s STAGE-CARDS no stage on %s (was %s): the planner's chain is built from the other cards; these stay expert owners in the price",
                    MARK, ",".join(f"{c}({w})" for c, w in sorted(new.items())) or "-", ",".join(sorted(old)) or "-")
    return new


#: pf2bspec-b2-1113: the layer range a stage card CAPTURED AT BOOT (card -> (l0, l1); a V100's boot capture records its graphs for ONE fixed range and
#: refuses every other one by name -- ``BootStage.stage.fit_reason``: "layers/kinds differ"). The seats REPORT it in the handshake (``pf2b_stage_info.boot_layers``,
#: ``formhp_pf2b_qsa.refresh_capability`` hands it here before every plan); the planner then gives such a card exactly that range or no stage at all
#: (:func:`_range_ok`, :func:`stage_pool`). Empty (no seat captured at boot) = the planner's free cut, unchanged. ONE immutable mapping, replaced in one assignment.
_BOOT_RANGES: Mapping[str, Tuple[int, int]] = types.MappingProxyType({})


def boot_ranges() -> Mapping[str, Tuple[int, int]]:
    return _BOOT_RANGES


#: pf5d-1113: the micro-batch WIDTH the V100 seats captured their graphs at (the hand-off inbox layout is part of what a graph bakes: ``V100Stage.fit_reason`` "hand-off inbox layout differs"; a shape the boot
#: did not capture is refused at run time, ``capture_forbidden``). None = no seat reported one. A plan whose pool holds a boot-captured V100 card is priced at THIS width only (:func:`_pinned_widths`).
_BOOT_WIDTH: Optional[int] = None


def boot_width() -> Optional[int]:
    return _BOOT_WIDTH


def set_boot_width(w: Optional[Any]) -> Optional[int]:
    """Replace the boot-captured stage width (None / <= 0 clears it). One BOOT-WIDTH line when it changed."""
    global _BOOT_WIDTH
    try:
        new = int(w) if w is not None and int(w) > 0 else None
    except (TypeError, ValueError):
        new = None
    old, _BOOT_WIDTH = _BOOT_WIDTH, new
    if old != new:
        logger.info("%s BOOT-WIDTH %s (was %s): a plan with a boot-captured V100 stage is priced at this micro-batch width only (its graphs and inbox layout are recorded for it)", MARK, new, old)
    return new


#: pf5e-1113: what the boot-captured stage's POOLS were built for (card -> (request slots, tokens per request = pages-per-request x page)). A V100 seat's boot capture sizes its slots / page tables for the boot
#: spec's nominal episode (bootspec: DEFAULT_REQS=2 requests, prefix 131072 + 4 micro-batches); ``V100Stage.fit_reason`` refuses an episode that needs more ("the episode needs nslots=..., the held stage was built for ...")
#: and capture / allocation at run time is forbidden. The planner leaves such a card OUT of the chain of an episode that does not fit (named in ``dropped``), the way it already does for a boot range the episode may not
#: give it. Empty = no seat reported one.
_BOOT_CAPS: Mapping[str, Tuple[int, int]] = types.MappingProxyType({})


def boot_caps() -> Mapping[str, Tuple[int, int]]:
    return _BOOT_CAPS


def set_boot_caps(caps: Optional[Mapping[str, Any]]) -> Mapping[str, Tuple[int, int]]:
    """Replace the boot-captured pool capacities (``{card: (nslots, tokens)}`` or ``{card: {"nslots":, "tokens":}}``; junk and the host card left out). One BOOT-CAPS line when the set changed."""
    global _BOOT_CAPS
    ok: Dict[str, Tuple[int, int]] = {}
    for c, v in dict(caps or {}).items():
        try:
            ns, tk = (int(v["nslots"]), int(v["tokens"])) if isinstance(v, Mapping) else (int(v[0]), int(v[1]))
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if str(c) != HOST_CARD and ns > 0 and tk > 0:
            ok[str(c)] = (ns, tk)
    new = types.MappingProxyType(ok)
    old, _BOOT_CAPS = _BOOT_CAPS, new
    if dict(old) != dict(new):
        logger.info("%s BOOT-CAPS %s (was %s): a boot-captured card joins an episode only when its request count and its end position fit the pools its capture was sized for",
                    MARK, ",".join(f"{c}[{a} req, {b} tok]" for c, (a, b) in sorted(new.items())) or "-", ",".join(sorted(old)) or "-")
    return new


def boot_cap_short(card: str, requests: int, prefix_end: int) -> Optional[str]:
    """None = the episode fits the pools the card's boot capture was sized for (or the card has none); else the NAMED reason."""
    cap = _BOOT_CAPS.get(card)
    if cap is None:
        return None
    ns, tk = cap
    if int(requests) > ns:
        return f"the episode has {int(requests)} requests, its boot pools hold {ns}"
    if int(prefix_end) > tk:
        return f"the episode ends at {int(prefix_end)} tokens, its boot pools hold {tk} per request"
    return None


def _pinned_widths(widths: Sequence[int], pool: Sequence[str]) -> Tuple[int, ...]:
    """The widths a plan over ``pool`` may use: the boot width alone while a boot-captured V100 card is in the pool (else ``widths`` as given)."""
    bw = _BOOT_WIDTH
    if bw and any(c in _BOOT_RANGES and c in V100_CARDS for c in pool):
        return (int(bw),)
    return tuple(int(w) for w in widths)


def set_boot_ranges(ranges: Optional[Mapping[str, Any]]) -> Mapping[str, Tuple[int, int]]:
    """Replace the set of boot-captured stage ranges (``None`` / empty clears it); an entry that is not a ``(l0, l1)`` with ``0 <= l0 < l1`` is left out; the host card never
    pins. One BOOT-RANGES line when the set changed. -> the new mapping."""
    global _BOOT_RANGES
    ok: Dict[str, Tuple[int, int]] = {}
    for c, r in dict(ranges or {}).items():
        try:
            l0, l1 = int(r[0]), int(r[1])
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if str(c) != HOST_CARD and 0 <= l0 < l1:
            ok[str(c)] = (l0, l1)
    new = types.MappingProxyType(ok)
    old, _BOOT_RANGES = _BOOT_RANGES, new
    if dict(old) != dict(new):
        logger.info("%s BOOT-RANGES %s (was %s): a card with a boot capture gets exactly this range or no stage (its graphs are recorded for it, a capture at run time is forbidden)",
                    MARK, ",".join(f"{c}[{a},{b})" for c, (a, b) in sorted(new.items())) or "-",
                    ",".join(f"{c}[{a},{b})" for c, (a, b) in sorted(old.items())) or "-")
    return new


#: ---- pf2b5k-1110 (Ae2): the VRAM OFFER of the Hauptverteiler per card, read at the planning event (formhp_pf2b_book.offers; the pattern of ``_fp_of``). The planner
#: only READS it and prices; the household decides. ``free_mib`` = capacity above the plan line (+ the pool's free), ``ceiling_mib`` = the MiB of expert places the
#: card may give away to the 5090 for the episode, ``lend_ok`` = the household's lend path stands (a card without it gives nothing). The user reserve is INSIDE the
#: household's plan line, so it is not deducted again. ``src`` "household" | "seed" (no reading: the seed rows, named).
@dataclasses.dataclass(frozen=True)
class Offer:
    card: str
    free_mib: float
    ceiling_mib: float = 0.0
    lend_ok: bool = False
    fresh: bool = True
    src: str = "household"

    @property
    def swap_mib(self) -> float:
        """The MiB of expert places this card may give away (0 without a lend path)."""
        return max(0.0, float(self.ceiling_mib)) if self.lend_ok else 0.0


V100_SWAP_ENV = "FLLIPER_FORMHP_PF2B_V100_SWAP_NOT_HOST"


def host_takes_swap(card: str) -> bool:
    """formhp-pf2b-v100padshape-1201 (447): whose displaced experts the 5090's room takes for an episode -- the P2P partner cards' (the 3080s:
    their experts move card -> card into the 5090's room). A V100 that lends places gives rows whose experts stand in its form copies and come
    home from there (V100YIELD); nothing of it goes to the 5090. Since the V100 offer carries a lend path ("v100a=free1821/ceil10022/lend1/
    household") its lent MiB counted as the 5090's need and halved the 3080s' share of the 5090 room.

    Z1E75 (bcb365f770) 01.12., 523 697 tokens, both V100 in the pool: "verdict=pf2a reason=vram / rules: no cut fits (swap ceiling,
    the 5090 room, ...)" -- the pinned five-card cut needs 5901 + 5901 MiB of the 3080s in the 5090's room (limit 12 396) and was charged 783 MiB
    of v100a on top: 12 584. The request ran today's way, 165.6 s. ``FLLIPER_FORMHP_PF2B_V100_SWAP_NOT_HOST=0`` = every lending card, as before."""
    import os as _os

    if str(_os.environ.get(V100_SWAP_ENV, "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        return True
    return str(card) in SWAP_CARDS


def seed_offer(r: "CardRates") -> Offer:
    """The offer when nobody read the household: the seed rows (``free_mib`` above the plan line, the 3080's swap ceiling). The V100 seed free is a boot-time
    figure (7xc4d: 2.2 / 9.4 GiB over the line where the live value was 35 / 67 MiB) -- the line names ``src=seed``."""
    can = r.name in SWAP_CARDS
    return Offer(r.name, max(0.0, r.free_mib - PLAN_LINE_MIB), SWAP_CEILING_FRAC * r.expert_mib if can else 0.0, can, True, "seed")


def _offer_for(c: str, r: "CardRates") -> Offer:
    off = (getattr(_CTX, "offers", None) or {}).get(c)
    return off if off is not None else seed_offer(r)


def _offer_text(o: Offer) -> str:
    return f"free{o.free_mib:.0f}/ceil{o.ceiling_mib:.0f}/lend{int(o.lend_ok)}/{o.src}" + ("" if o.fresh else "/stale")


#: pf2b5k-1110 (Ae3): the EXECUTOR's capability "gives the 5090's dense copies of the episode's non-host layers free and reloads them at the end" (a FACT of the
#: executor, like QSA_CAPABLE: no report = not capable). Today ``formhp_pf2b_swapbuild`` COPIES the dense weights (the 5090 keeps them): the credit is 0, named
#: ``why=executor_copies``. The executor sets it (``set_exec_releases_dense(True)``) when it really frees and reloads per episode; ``plan(dense_release=)`` overrides.
_EXEC_DENSE: Tuple[bool, str] = (False, "executor_copies")


def set_exec_releases_dense(flag: bool, why: str = "") -> None:
    """The executor reports (``True``) that it releases the host's dense copies of the layers on other cards per episode and reloads them after it."""
    global _EXEC_DENSE
    _EXEC_DENSE = (True, "executor_releases") if flag else (False, str(why or "executor_copies"))


def exec_releases_dense() -> Tuple[bool, str]:
    return _EXEC_DENSE


#: pf2b5k-1110: ``owner_follow`` = a stage card hands its OWN experts of the
#: layers of the OTHER stages to those stages' cards for the episode (like the flip of the 27B), so its owner traffic (b) for those layers is local. The executor does NOT
#: build that move yet -> a FACT of the executor like QSA_CAPABLE: no report = not capable: the variant is priced and named on the plan line (``owner_follow[...] priced``)
#: but not chosen. ``plan(owner_follow=True)`` chooses it (what-if / the day the executor reports it).
_EXEC_FOLLOW: Tuple[bool, str] = (False, "executor_cannot_move_experts_to_stages")


def set_exec_owner_follow(flag: bool, why: str = "") -> None:
    global _EXEC_FOLLOW
    _EXEC_FOLLOW = (True, "executor_moves_experts") if flag else (False, str(why or "executor_cannot_move_experts_to_stages"))


def exec_owner_follow() -> Tuple[bool, str]:
    return _EXEC_FOLLOW


def _dense_release_now() -> Tuple[bool, str]:
    v = getattr(_CTX, "dense_release", None)
    if v is None:
        return _EXEC_DENSE
    return (True, "plan(dense_release=True)") if v else (False, "plan(dense_release=False)")


STAGE_CARDS_ENV = "FLLIPER_FORMHP_PF2B_STAGE_CARDS"


def stage_cards_env() -> Optional[Tuple[str, ...]]:
    """``FLLIPER_FORMHP_PF2B_STAGE_CARDS`` (e.g. ``5090,3080a,3080b``): the cards the chain may be built from; unset = every card of the five that is not
    in :func:`no_stage_cards`. Unlike ``STAGE_ORDER`` it fixes the SET, the planner still searches the order. Must contain the 5090."""
    per_call = getattr(_CTX, "cards", None)   # formhp-einecode FORCE: ``plan(cards=...)`` names the SET for ONE planning call (the forced PF2b test episodes); it wins over the environment
    raw = ",".join(per_call) if per_call else str(os.environ.get(STAGE_CARDS_ENV, "") or "").strip()
    if not raw:
        return None
    cards = tuple(x.strip().lower() for x in raw.split(",") if x.strip())
    bad = [c for c in cards if c not in known_cards()]
    if bad or len(set(cards)) != len(cards) or HOST_CARD not in cards:
        raise ValueError(f"{STAGE_CARDS_ENV if not per_call else 'plan(cards=...)'}={raw!r}: cards must be distinct, known ({', '.join(known_cards())}) and include the {HOST_CARD}")
    return cards


def stage_pool(rs: Mapping[str, "CardRates"], *, width: int, prefix_end: int, requests: int, episode_tokens: int, fam: Sequence[bool],
               cap_mib: Optional[Mapping[str, float]] = None) -> Tuple[List[str], Dict[str, str]]:
    """pf2bplan-1110, room rule per decision 11.11.: (the non-host cards the chain may use, card -> why one was left out). Left out ONLY for SERVICE
    reasons: not in ``STAGE_CARDS_ENV``, no stage service (:func:`no_stage_cards`), no current free figure (the caller filters ``unmeasured``).
    ROOM is not a pool boundary: a household cap (``cap_mib``) or an Ae2 offer that cannot hold even a one-layer stage does NOT take the card out --
    the need rides on the plan (``need_mib`` / ``limit_mib``) and the episode's booking asks the Hauptverteiler for the room. ``cap_mib`` is kept in
    the signature for the callers that still pass a figure; it no longer excludes. The 5090 is always in."""
    env = stage_cards_env()
    out: List[str] = []
    dropped: Dict[str, str] = {}
    for c in CARDS5:
        if c == HOST_CARD or c not in rs:
            continue
        if env is not None and c not in env:
            dropped[c] = f"not in {STAGE_CARDS_ENV}"
            continue
        ns = _NO_STAGE.get(c)
        if ns:
            dropped[c] = ns
            continue
        pin = _BOOT_RANGES.get(c)
        if pin is not None and not _range_ok(c, fam, pin[0], pin[1]):    # pf2bspec-b2-1113: its boot range holds a layer this episode must not give it (no-QSA set / PLE)
            dropped[c] = f"boot range [{pin[0]},{pin[1]}) not allowed in this episode (QSA / PLE rule)"
            continue
        short = boot_cap_short(c, requests, prefix_end) if pin is not None else None     # pf5e-1113: the boot pools of a pinned card hold this episode, or the card sits it out (named)
        if short:
            dropped[c] = short
            continue
        # Decision 11.11.: a household cap is NO pool boundary anymore -- ``cap`` stays read only to name the card's own room on the
        # plan line (vram() carries need/limit for the booking), every card with a service keeps its place.
        out.append(c)
    return out, dropped


#: REAL_RUNNER 09.11. (V100-Sitz F10): the PLE layers (zero-based; NF ``ple_layer_ids=[2]`` one-based -> layer 1) -- the V100 stage has no PLE port
#: (fp16 / 1Cat): no V100 segment holds one (hard rule of the cut; the V100's named refusal ``ple_layers`` stays as the safety net).
#: ``FLLIPER_FORMHP_PF2B_PLE_LAYERS`` = comma list (zero-based) overrides; the host sets it from the model config (formhp_pf2b_exec).
PLE_LAYERS: frozenset = frozenset({1})


def set_ple_layers(layers) -> None:
    """The model's PLE layers, zero-based (formhp_pf2b_exec from ``config.ple_layer_ids`` - 1)."""
    global PLE_LAYERS
    PLE_LAYERS = frozenset(int(x) for x in layers)


def _ple_free(card: str, l0: int, l1: int) -> bool:
    if card not in V100_CARDS:
        return True
    raw = os.environ.get("FLLIPER_FORMHP_PF2B_PLE_LAYERS")
    ple = frozenset(int(x) for x in raw.split(",") if x.strip()) if raw is not None else PLE_LAYERS
    return not any(l in ple for l in range(int(l0), int(l1)))


#: V100 -> 3080 (corrected 08.11.): NO exclusion and NO relay -- the ordering problem has been solved since 22.10.
#: (Fix A: read-back fence at the sender + trailer check / re-read at the 3080; formhp_pf2b_frame, the hand-off's ``framed`` layout).
#: The planner prices every order; a V100 -> 3080 hand-off carries the framing (512/496 bytes on the wire, the re-reads measured).
def handoff_framed(src: str, dst: str) -> bool:
    return src in V100_CARDS and dst in SWAP_CARDS


# ---------------------------------------------------------------------------------------------------------------------------------------------
# V100 QSA: capability, correctness conditions, cost items (design v100-attention-pf2b-design-1109 §5; answers P1-P4, 09.11.)
# ---------------------------------------------------------------------------------------------------------------------------------------------


def v100_qsa_switch() -> bool:
    """``FLLIPER_FORMHP_PF2B_V100_QSA`` (default ON)."""
    return _flag(V100_QSA_ENV)


def v100_yarn_switch() -> bool:
    """``FLLIPER_FORMHP_PF2B_V100_YARN`` (default ON): a V100 computes its QSA layers for a staged-YaRN stage >= 2 with the host's angles."""
    return _flag(V100_YARN_ENV)


def rope_extra_rows(stage: int) -> int:
    """(406) The rows a CUDA stage card's RoPE reserve holds BELOW the block of staged-YaRN stage ``stage`` (yarn_staged.stage_offsets: block f of
    the ONE cos / sin cache sits at original x (1 + ... + (f - 1)); the stage service fills the reserve as a prefix up to offset + max_ctx,
    ``_ensure_stage_rope``). 0 for stage 1 or without a staged rotary."""
    st, lim = max(1, int(stage or 1)), _ROPE_STAGE1
    if st <= 1 or lim is None:
        return 0
    return int(lim) * (st * (st - 1) // 2)


_CAP_LOCK = threading.Lock()


def _capable_change(update, why: str) -> None:
    """Install ``update(old set)`` as the capability set (read-modify-write under a lock: peer events arrive from several threads) and NAME the change
    (old -> new, an event, once per change; review B6)."""
    global QSA_CAPABLE
    with _CAP_LOCK:
        old = QSA_CAPABLE
        QSA_CAPABLE = new = frozenset(update(old))
    if old != new:
        logger.info("%s V100-QSA capability changed (%s): [%s] -> [%s]", MARK, why, ",".join(sorted(old & V100_CARDS)) or "none",
                    ",".join(sorted(new & V100_CARDS)) or "none")


def set_qsa_capable(cards) -> None:
    """The cards that REPORT they compute QSA correctly (formhp_pf2b_exec from the V100 handshakes, ``pf2b_stage_info.qsa == 1``). The CUDA cards
    are always capable (their own kernels); a V100 is capable only when named here. This REPLACES the whole set -- call it with every V100 that is
    capable now; for single peer events use :func:`set_qsa_capable_card`."""
    named = frozenset(str(c) for c in cards)
    _capable_change(lambda old: CUDA_CARDS | named, "set")


def set_qsa_capable_card(card: str, ok: bool) -> None:
    """One peer event: ``card`` reports the capability (``ok``: the handshake's ``qsa == 1``) or loses it (``not ok``: the peer is gone / reports
    ``qsa == 0``); the other cards keep their state. A CUDA card is always capable (``ok=False`` for it is ignored)."""
    card = str(card)
    _capable_change(lambda old: (old | {card}) if ok else ((old - {card}) | CUDA_CARDS), f"{card} {'reports' if ok else 'lost'}")


def set_rope_stage1_limit(n: Optional[int]) -> None:
    """Staged YaRN's stage-1 limit (the ORIGINAL context, e.g. 262144 from ``pf2b_offer.rope.original``): a V100 has no YaRN port, so it carries
    QSA only while the request's end <= n. ``None`` = the deployment has no staged YaRN (no bound). Unset keeps the conservative default
    ``ROPE_STAGE1_DEFAULT``."""
    global _ROPE_STAGE1
    _ROPE_STAGE1 = None if n is None else int(n)


def no_qsa_reasons(prefix_end: int, v100_qsa: Optional[bool], rope_stage: int = 1) -> Dict[str, str]:
    """card -> why it takes NO QSA layer in this episode (only CORRECTNESS reasons, joined with '+'; a card absent from the dict may carry QSA, at its
    price). ``capability`` = not in ``QSA_CAPABLE`` (no report = not capable, P3); ``switch-off`` = ``FLLIPER_FORMHP_PF2B_V100_QSA=0``;
    ``image`` = the episode HAS image / mRoPE positions (``v100_qsa=False``); ``mm-unknown`` = the caller does not say whether the episode is
    text-only (``v100_qsa=None``; P4: the planner only sees rows and the prefix, never the batch's mm_inputs -- in doubt no V100 QSA, but the
    episode is planned and run, never refused); ``yarn>N`` = the request ends beyond the positions of its staged-YaRN stage (N = stage-1 limit x
    ``rope_stage``); ``yarn-stage-F`` = a request of stage F >= 2 with the V100's stage port switched off (``V100_YARN_ENV``; (406))."""
    out: Dict[str, str] = {}
    sw = v100_qsa_switch()
    lim = _ROPE_STAGE1
    st = max(1, int(rope_stage or 1))
    yarn_port = v100_yarn_switch()
    if lim is not None and st > 1 and yarn_port:
        lim = int(lim) * st
    for c in sorted(V100_CARDS):
        why: List[str] = []
        if c not in QSA_CAPABLE:
            why.append("capability")
        if not sw:
            why.append("switch-off")
        if v100_qsa is False:
            why.append("image")
        elif v100_qsa is None:
            why.append("mm-unknown")
        if st > 1 and not yarn_port:
            why.append(f"yarn-stage-{st}")
        if lim is not None and int(prefix_end) > int(lim):
            why.append(f"yarn>{int(lim)}")
        if why:
            out[c] = "+".join(why)
    for c in sorted(CUDA_CARDS):
        if c not in QSA_CAPABLE:   # unreachable by set_qsa_capable (CUDA cards are always in); a monkeypatched set stays honest
            out[c] = "capability"
    return out


def _no_qsa_cards(prefix_end: int, v100_qsa: Optional[bool]) -> frozenset:
    return frozenset(no_qsa_reasons(prefix_end, v100_qsa))


#: the planning call's QSA exclusions (per THREAD: the gate's worker and the stages worker may plan two episodes at once)
_CTX = threading.local()


def _no_qsa_now() -> frozenset:
    """The exclusions of the plan in progress on this thread; outside a plan the static view (capability / switch / YaRN-free / text-only)."""
    v = getattr(_CTX, "no_qsa", None)
    return v if v is not None else _no_qsa_cards(0, True)


def kv_wire_ms(r: "CardRates", rows: float, n_attn: int) -> float:
    """KV_OUT of ``n_attn`` QSA layers for ``rows`` rows over the card's link (K + V int8_g64 + the indexer key = ``KV_WIRE_BYTES`` per row and
    layer); zero on the host card (planner P1: every other card, 3080 and V100, the same physics)."""
    if r.name == HOST_CARD or n_attn <= 0:
        return 0.0
    return float(n_attn) * float(rows) * KV_WIRE_BYTES / (max(1e-3, r.link_gbps) * 1e9) * 1e3


def kv_in_ms(r: "CardRates", n_attn: int, prefix0: float) -> float:
    """KV_IN once per EPISODE: the cached prefix's K / V / indexer keys of ``n_attn`` QSA layers into the stage card (fill time)."""
    return kv_wire_ms(r, prefix0, n_attn)


def v100_kv_hold_bytes(ntok: int, max_reqs: int = 1) -> int:
    """Bytes ONE V100 QSA layer holds in KV / indexer pages for an episode whose requests end at ``ntok`` tokens: the V100 stage sizes its pages PER
    REQUEST for the full length -- ``formhp_pf2b_compute_1cat.Pages`` (desk/formhp-v100qsa-1109 @ dd9215af9, line 1265ff.): ``reqs = [[r, 0, ntok] for r in
    range(max_reqs)]``, ``ntok = max(max_ctx, rest_tokens + prefix0)``; per request ``n = ceil(ntok / 64)`` K / V pages and ``ceil(ceil(ntok / 4) / 64)``
    indexer pages (at least 1), plus ONE scratch page of each; ``planned_bytes`` per attention layer:
    ``2 * hkv * pages_total * page * head_dim * 2 + ipages_total * page * idx_dim * 2``. So the hold is ~``max_reqs`` x 2112 B per token and layer
    (a shared page pool, later, makes this smaller again). The planner's ``ntok`` is the episode's prefix end; its ``requests`` stands for ``max_reqs``."""
    page, R = V100_KV_PAGE, V100_IDX_RATIO
    ntok, reqs = max(int(ntok), 1), max(1, int(max_reqs))
    n = -(-ntok // page)
    ni = max(-(-(-(-ntok // R)) // page), 1)
    return 2 * V100_KV_HKV * (reqs * n + 1) * page * V100_KV_HEAD_DIM * 2 + (reqs * ni + 1) * page * V100_IDX_DIM * 2


def v100_qsa_items(n_attn: int, prefix_end: int, episode_tokens: int, requests: int = 1) -> Dict[str, float]:
    """MiB a V100 card holds for ``n_attn`` QSA layers (the cost items the plan line names): ``kv`` the fp16 K / V (+ indexer keys) pages of
    ``requests`` requests at the prefix end per layer (:func:`v100_kv_hold_bytes`), ``kv_in`` the KV_IN receive buffer (cached prefix at the episode start), ``rope`` the per-episode RoPE table, ``select``
    the select-logits workspace. Zero when the card holds no QSA layer."""
    if n_attn <= 0:
        return {"kv": 0.0, "kv_in": 0.0, "rope": 0.0, "select": 0.0}
    pre0 = max(0.0, float(prefix_end) - float(episode_tokens))
    mib = float(1 << 20)
    return {"kv": n_attn * v100_kv_hold_bytes(prefix_end, requests) / mib, "kv_in": n_attn * pre0 * V100_QSA_KVIN_BYTES / mib,
            "rope": float(prefix_end) * V100_ROPE_BYTES / mib, "select": V100_SELECT_MIB}


def _card_attn(stages: Sequence["Stage"]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for st in stages:
        if st.layers > 0:
            out[st.card] = out.get(st.card, 0) + st.attn
    return out


def qsa_cost(stages: Sequence["Stage"], width: int, prefix0: int, prefix_end: int, episode_tokens: int,
             rs: Mapping[str, "CardRates"], requests: int = 1) -> Dict[str, Dict[str, float]]:
    """The QSA cost items of the plan per non-host card that holds QSA layers (what the plan line names): ``wire_ms`` = KV_OUT per micro-batch of
    ``width`` rows, ``kv_in_ms`` = KV_IN once per episode (P1: every card but the 5090); a V100 also ``kv`` / ``kv_in`` / ``rope`` / ``select`` MiB
    (:func:`v100_qsa_items` -- the same numbers :func:`vram` charges)."""
    out: Dict[str, Dict[str, float]] = {}
    for c, na in _card_attn(stages).items():
        if c == HOST_CARD or na <= 0 or c not in rs:
            continue
        d = {"wire_ms": kv_wire_ms(rs[c], width, na), "kv_in_ms": kv_in_ms(rs[c], na, prefix0)}
        if c in V100_CARDS:
            d.update(v100_qsa_items(na, prefix_end, episode_tokens, requests))
        out[c] = d
    return out


def _say_no_qsa_once(reasons: Mapping[str, str]) -> None:
    """The named line, once per boot and reason kind (capability / mm-unknown / switch-off): which cards the planner keeps free of QSA and why."""
    said = _STATE["no_qsa_said"]
    for kind in ("capability", "switch-off", "mm-unknown"):
        cards = sorted(c for c, w in reasons.items() if kind in w.split("+"))
        if cards and kind not in said:
            said.add(kind)
            txt = {"capability": "not reported capable (set_qsa_capable / pf2b_stage_info.qsa == 1): no V100 QSA layer is planned there until the card reports it",
                   "switch-off": f"{V100_QSA_ENV}=0",
                   "mm-unknown": "the planner is not told whether the episode is text-only (plan(v100_qsa=...)); in doubt no V100 QSA -- the episode is "
                                 "still planned and run, never refused"}[kind]
            logger.info("%s V100-QSA OFF reason=%s cards=%s: %s (once per boot)", MARK, kind, ",".join(cards), txt)



#: orders priced exactly (flow shop) after the DP ranked all permutations by their pace -- ALL of them (08.11.: with V100 -> 3080 allowed the
#: DP's pace misranks: top 6 found 9.9k tok/s for 64k from prefix 0, all 120 find 10.7k; +80 ms of CPU on the gate's worker thread, never the
#: scheduler's)
TOP_ORDERS = 120
#: plans (by exact makespan) the segment search refines
REFINE_TOP = 3
#: V100 plans (by exact makespan, per width) priced with ``owner_follow``, and the shares of the experts that move
FOLLOW_TOP = 3
FOLLOW_FRACS = (1.0, 0.5, 0.25)
#: A card may own SEVERAL non-contiguous segments (a V100 holds the GDN runs between the QSA layers) when that
#: relieves the busiest card; every extra hand-off is priced (HC stream + argument block at the link rate + a fixed latency). Default ON.
SEGMENTS_ENV = "FLLIPER_FORMHP_PF2B_SEGMENTS"
#: hand-off ring depth (micro-batches) of a segment's inbox: two groups in flight (formhp_pf2b_program.compose's default)
HANDOFF_DEPTH = 2 * IN_FLIGHT
#: fixed latency of one hand-off (flag + device wait): P2P through the switch vs. a V100 BAR1 window (pfcollect: ~0.7 ms fixed per window)
HANDOFF_FIX_MS = {"p2p": 0.05, "bar1": 0.7}
#: a refined (multi-segment) cut must beat the contiguous one by this much in the estimate
SEG_MIN_GAIN = 0.01
SEG_MAX_ITERS = 60
#: owners that hold no stage still bound the pace with their expert arrival
OWNERS = CARDS   # formhp-pf2b-world-1121: every card of the world (was the literal five)

_LIVE: Dict[str, float] = {}
_LIVE_LOCK = threading.Lock()
#: EWMA weight of a new PREFILLCLOCK round in the 5090's expert rate
LIVE_ALPHA = 0.2
#: a round below this many rows says little about the per-row rate (fixed costs per window dominate)
LIVE_MIN_ROWS = 8192


def _flag(name: str, default: str = "1") -> bool:
    return str(os.environ.get(name, default) or default).strip().lower() not in ("0", "false", "no", "off")


def enabled() -> bool:
    return _flag(ENV)


def runner_on() -> bool:
    return _flag(RUNNER_ENV)


def stage_order() -> Optional[Tuple[str, ...]]:
    """The order fixed by ``FLLIPER_FORMHP_PF2B_STAGE_ORDER``; None = the planner searches every order of the five cards."""
    raw = str(os.environ.get(ORDER_ENV, "") or "").strip()
    if not raw:
        return None
    order = tuple(x.strip().lower() for x in raw.split(",") if x.strip())
    bad = [c for c in order if c not in known_cards()]
    if bad or len(set(order)) != len(order) or HOST_CARD not in order:
        raise ValueError(f"{ORDER_ENV}={raw!r}: cards must be distinct, known ({', '.join(known_cards())}) and include the {HOST_CARD}")
    return order


def families(layers: int = LAYERS, interval: int = FULL_ATTENTION_INTERVAL) -> Tuple[bool, ...]:
    """True = QSA (full attention) layer. Same layout as the flip planner (``p_layer_split.hybrid_families``: id % k == k - 1)."""
    try:
        from flliper.srt.pdflip import p_layer_split as _pls

        return tuple(f == _pls.FAMILY_ATTENTION for f in _pls.hybrid_families(int(layers), int(interval)))
    except Exception:  # noqa: BLE001 -- the pure fallback, the same rule
        k = int(interval)
        return tuple((i % k) == k - 1 for i in range(int(layers)))


def qsa_layers(n: int) -> List[bool]:
    """The QSA (full attention) mask of an ``n``-layer stack as a plain list of bool, True = QSA layer -- the layout ``formhp_pf2b_exec._qsa_layers``
    expects. Same rule as ``families`` (every ``FULL_ATTENTION_INTERVAL``-th layer, id % k == k - 1), only in list form."""
    return list(families(int(n), FULL_ATTENTION_INTERVAL))


def v100_graph_rates(paths: Sequence[str], base: Mapping[str, CardRates]) -> Dict[str, CardRates]:
    """The V100 rows of a graph measurement (``PF2B-V100GRAPH``: the graph bench, or the device test's stage rates in the same format): per label
    (v100a / v100b) the GDN and QSA layer GRAPH times per width replace the seed (src "G"). The measurement runs at ONE prefix (JSON ``prefix``,
    default ``V100_GRAPH_PREFIX`` = 32768): its QSA time includes the prefix cost, so it is converted to the PREFIX-FREE base the planner's
    ``layer_ms`` expects, ``qsa0(m) = graph(m) - qsa_per_1k * (m / REF_W) * prefix / 1000`` (design §5.1; the per-1k coefficient stays). JSON key
    ``qsa_rate`` ("stage" = the device test's per-layer stage time, default "bench9") is carried to the plan line. Unreadable files are skipped
    (an instrument)."""
    import json

    out: Dict[str, CardRates] = {}
    for path in paths:
        try:
            d = json.load(open(path))
        except Exception:  # noqa: BLE001
            continue
        lab = str(d.get("label", ""))
        if lab not in base:
            continue
        try:
            pre = float(d.get("prefix", V100_GRAPH_PREFIX))
        except (TypeError, ValueError):
            pre = float(V100_GRAPH_PREFIX)
        try:
            k = float(d["qsa_per_1k"]) if d.get("qsa_per_1k") is not None else base[lab].qsa_per_1k      # (478) the file's own coefficient wins
        except (TypeError, ValueError):
            k = base[lab].qsa_per_1k
        gdn = tuple(sorted((int(r["width"]), float(r["graph_ms"])) for r in d.get("results", []) if r.get("layer") == "gdn"))
        qsa = tuple(sorted((int(r["width"]), float(r["graph_ms"]) - k * (float(r["width"]) / REF_W) * pre / 1000.0)
                           for r in d.get("results", []) if r.get("layer") == "qsa"))
        if gdn:
            out[lab] = dataclasses.replace(base[lab], gdn=gdn, qsa0=qsa or base[lab].qsa0, qsa_per_1k=k, src="G",
                                           qsa_rate=str(d.get("qsa_rate", "bench9")) if qsa else base[lab].qsa_rate)
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-cardrates-1202 (478): a row for EVERY card of the world.
# ``SEED`` is the bench tool's output of 07./08.11. for the five cards of this rig, copied in by hand; a card with another name had no row (``rates()``:
# KeyError). Now: a card's layer times come from ITS measurement file (``RATES_ENV``: the tool's JSON, read by the rule the built-in rows were written by --
# test: the file of 07.11. gives the built-in rows of 5090 / 3080a / 3080b), its link from the launch (``link=``), its expert space from the boot plan
# (formhp_pf2b_bootspec.expert_arena_from_boot), its owner share live (``note_owner``). Until a file names it, a card without a built-in row plans on a START
# row (the built-in row of the first card of its kind; ``src`` "?") and is NAMED with the command that measures it -- it is not left out: PF2b stays on.
# Fremdprojekte: none new -- the measuring tool is this fork's own (desk/attnbench-1107), the file format is its output.
# ---------------------------------------------------------------------------------------------------------------------------------------------
START_SRC = "?"      # nobody measured this card: the row of another card of its kind
FILE_SRC = "F"       # read from the card's measurement file
RATES_STATS: Dict[str, int] = {"reads": 0, "rows": 0, "start": 0, "said": 0}
_RATE_CACHE: Dict[str, Any] = {"key": None, "rows": None, "unrated": frozenset()}
_ARENA: Dict[str, float] = {}
UNRATED_NAME_EVERY = 64
BENCH_HINT = "python -m flliper.srt.pdflip.tools.attnbench --out <file>.json (no server on the cards meanwhile; --help says how), then " + RATES_ENV + "=<file>.json"


def known_cards() -> Tuple[str, ...]:
    """The names a switch may use: the world's cards in rank order, then the built-in rows the world does not name."""
    return tuple(CARDS) + tuple(c for c in SEED if c not in CARDS)


def kind_ref(card: str) -> str:
    """The built-in row a card WITHOUT its own starts from: the first card of its kind in the world the table was written for (host / CUDA partner / external)."""
    from flliper.srt.formhp_pf2b_program import WORLD_DEFAULT as _WD

    if str(card) == HOST_CARD:
        return _WD[0][0]
    ext = str(card) in V100_CARDS
    return next(n for i, (n, e) in enumerate(_WD) if i > 0 and bool(e) == ext)


def start_row(card: str) -> CardRates:
    """A start value, never a measurement of this card: named as such (``src`` "?")."""
    return dataclasses.replace(SEED[kind_ref(card)], name=str(card), src=START_SRC, owner_src="seed", free_mib=0.0)


def _by_width(d: Any) -> Dict[int, float]:
    return {int(w): float(v) for w, v in dict(d or {}).items() if v is not None and float(v) > 0.0}


def attnbench_rows(doc: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """label -> {gdn, qsa0, qsa_per_1k} of the bench tool's JSON (``layers[label]`` = part -> {width: ms}; ``meta.prefix`` = the prefix the QSA rows ran at), by
    the rule of the built-in rows: gdn = the GDN layer + the dense part; qsa0 = the prefix-free QSA layer (standard rows config) + the dense part; qsa_per_1k =
    (the QSA layer AT the prefix -- the faster of the standard config and the override -- minus qsa0) per 1k prefix tokens at ``REF_W`` rows. A label whose
    parts do not give all three is left out."""
    out: Dict[str, Dict[str, Any]] = {}
    try:
        pre = float((doc.get("meta") or {}).get("prefix") or 0.0)
    except (TypeError, ValueError):
        pre = 0.0
    for lab, parts in dict(doc.get("layers") or {}).items():
        try:
            dense = _by_width(parts.get("dense"))
            gdn = _by_width(parts.get("tot_gdn")) or {w: v + dense[w] for w, v in _by_width(parts.get("gdn")).items() if w in dense}
            q0 = {w: v + dense[w] for w, v in _by_width(parts.get("qsa0_std")).items() if w in dense}
            at = {}
            for key, part in (("tot_qsa_std", "qsa_std"), ("tot_qsa_ovr", "qsa_ovr")):
                tot = _by_width(parts.get(key)) or {w: v + dense[w] for w, v in _by_width(parts.get(part)).items() if w in dense}
                for w, v in tot.items():
                    at[w] = min(v, at.get(w, v))
            if not gdn or not q0 or REF_W not in q0 or REF_W not in at or not pre > 0.0:
                continue
            k = (at[REF_W] - q0[REF_W]) / (pre / 1000.0)
            if not (k >= 0.0 and math.isfinite(k)):
                continue
            out[str(lab)] = {"gdn": tuple(sorted(gdn.items())), "qsa0": tuple(sorted(q0.items())), "qsa_per_1k": float(k)}
        except Exception:  # noqa: BLE001 -- an unreadable label is left out, the others stand
            continue
    return out


def rate_paths(raw: Optional[str] = None) -> Tuple[str, ...]:
    """The files ``RATES_ENV`` names (a directory = its *.json in name order)."""
    text = str(os.environ.get(RATES_ENV, "") if raw is None else raw or "").strip()
    out: List[str] = []
    for item in (x.strip() for x in text.split(",") if x.strip()):
        if os.path.isdir(item):
            out += [os.path.join(item, n) for n in sorted(os.listdir(item)) if n.endswith(".json")]
        else:
            out.append(item)
    return tuple(out)


def rate_file_rows(paths: Sequence[str], base: Mapping[str, CardRates]) -> Dict[str, CardRates]:
    """The rows the files give for labels in ``base`` (later files win). Unreadable files are skipped (an instrument)."""
    import json

    out: Dict[str, CardRates] = {}
    for path in paths:
        try:
            d = json.load(open(path))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(d, dict):
            continue
        if isinstance(d.get("layers"), dict):
            for lab, r in attnbench_rows(d).items():
                if lab in base:
                    out[lab] = dataclasses.replace(out.get(lab, base[lab]), gdn=r["gdn"], qsa0=r["qsa0"], qsa_per_1k=r["qsa_per_1k"], src=FILE_SRC)
        elif d.get("results") is not None:
            out.update(v100_graph_rates([path], {**dict(base), **out}))
    return out


def base_rows() -> Dict[str, CardRates]:
    """Every row before the planning event's figures: the built-in rows, a START row for a world card that has none, and over both what the cards' measurement
    files say. Cached on the switch's text and the files' change times; the answer is the same in every rank process (same launch, same files)."""
    paths = rate_paths()
    stamp = []
    for p in paths:
        try:
            stamp.append((p, os.stat(p).st_mtime_ns))
        except OSError:
            stamp.append((p, -1))
    key = (tuple(stamp), tuple(CARDS))
    if _RATE_CACHE["key"] == key and _RATE_CACHE["rows"] is not None:
        return dict(_RATE_CACHE["rows"])
    rows: Dict[str, CardRates] = dict(SEED)
    start = [c for c in CARDS if c not in rows]
    for c in start:
        rows[c] = start_row(c)
    got = rate_file_rows(paths, rows) if paths else {}
    rows.update(got)
    unrated = frozenset(c for c in start if c not in got)
    RATES_STATS["reads"] += 1
    RATES_STATS["rows"] = len(got)
    RATES_STATS["start"] = len(unrated)
    _RATE_CACHE.update(key=key, rows=dict(rows), unrated=unrated)
    if got:
        logger.info("%s card rates from the measurement files (%s): %s", MARK, RATES_ENV,
                    ", ".join(f"{c} gdn {rows[c].gdn[0][1]:.2f} / qsa0 {rows[c].qsa0[0][1]:.2f} ms at {rows[c].gdn[0][0]} rows, {rows[c].qsa_per_1k:.4f} ms per 1k prefix"
                              for c in sorted(got)))
    return dict(rows)


def unrated_cards() -> frozenset:
    """The world's cards that plan on a START row (no built-in row, no measurement file)."""
    base_rows()
    return frozenset(_RATE_CACHE["unrated"])


def _arena_mib(card: str) -> Optional[float]:
    """The expert space the boot plan dealt this card (MiB); None without a boot plan. Kept once read."""
    if card in _ARENA:
        return _ARENA[card]
    try:
        from flliper.srt import formhp_pf2b_bootspec as _bs

        got = _bs.expert_arena_from_boot()
    except Exception:  # noqa: BLE001 -- no boot plan in this process (a tool, a test)
        got = None
    if not got:
        return None
    for rank, c in enumerate(CARDS):
        if rank in got:
            _ARENA[c] = float(got[rank])
    return _ARENA.get(card)


#: a V100 that cannot be a STAGE for want of a current free figure is named the first time and then every this many
V100_UNMEASURED_NAME_EVERY = 64
_V100_FREE_STATE: Dict[str, int] = {"asks": 0, "nvml": 0, "word7": 0, "unmeasured": 0}


class Rates(dict):
    """``rates()``'s dict (card name -> :class:`CardRates`) plus ``unmeasured``: the V100 cards with no current free figure. They STAY in the dict -- the experts on a V100 compute in
    every episode, so the card is an expert OWNER in the price (PF2a, ``moe``, the owners outside the stages) with or without a figure -- and only drop out as STAGE candidates
    (``_plan`` keeps them out of the orders; their ``free_mib`` is 0.0, never a seed). A plain dict (a test's own ``rs``) has none."""

    unmeasured: frozenset = frozenset()
    #: (478) the world's cards that plan on a START row (no built-in row, no measurement file): planned, and named
    unrated: frozenset = frozenset()


def _v100_free(card: str) -> Optional[Tuple[float, str]]:
    """The V100's free MiB as the household has it now -- the planning event's NVML reading, else board word 7 within its heartbeat age (``v100_free_now``: NEVER an ask) -- as
    ``(free_mib, "nvml" | "word7")``; None = the card has no household / no current figure. Never a seed."""
    try:
        from flliper.srt import formhp_vram_haus as _vh
        from flliper.srt.formhp_pf2b_program import RANKS

        r = RANKS.get(card)
        return None if r is None else _vh.v100_free_now(int(r))
    except Exception:  # noqa: BLE001 -- no figure: the card is no stage candidate (named by the caller)
        return None


#: S5b (H9): the activation numbers a stage card REPORTS (handshake ``pf2b_stage_info.stage_bytes`` = {"acts_row": {"common","gdn","qsa","moe"} bytes per row, "meta_req": bytes per request,
#: "headroom_fixed": bytes, "graph_need_mib": the graph pool, a Posten of its own at the booking}) -- the SAME table the stage allocates its buffers from, so the planner prices what the
#: stage really takes. Replaced as a whole per planning event (``set_reported_stage_bytes``); a card without a report keeps the seed rows (``TRANSIENT_MIB_PER_ROW``).
_REPORTED: Dict[str, Mapping[str, Any]] = {}


def set_reported_stage_bytes(by_card: Mapping[str, Mapping[str, Any]]) -> None:
    """Replace the whole set of reported stage byte tables (card name -> table); a malformed table is left out (the card keeps the seed)."""
    ok: Dict[str, Mapping[str, Any]] = {}
    for c, t in (by_card or {}).items():
        try:
            a = t["acts_row"]
            if all(float(a.get(k, 0.0)) >= 0.0 for k in ("common", "gdn", "qsa", "moe")) and float(t.get("meta_req", 0.0)) >= 0.0 and float(t.get("headroom_fixed", 0.0)) >= 0.0:
                ok[str(c)] = t
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    _REPORTED.clear()
    _REPORTED.update(ok)


def reported_stage_bytes() -> Dict[str, Mapping[str, Any]]:
    return dict(_REPORTED)


def _transient_mib(card: str, width: int, requests: int, n_attn: int, n_lay: int) -> float:
    """The computing micro-batch's transients on a stage card, MiB: the REPORTED table when the card sent one (activations per row of the kinds its layers have -- the common part, the
    larger of the GDN / QSA part, the MoE part -- times the width, the meta per request, the fixed headroom), else the seed per row."""
    t = _REPORTED.get(card)
    if t is None:
        return TRANSIENT_MIB_PER_ROW * width
    a = t["acts_row"]
    kinds = [float(a.get("gdn", 0.0))] if n_lay - n_attn > 0 else []
    kinds += [float(a.get("qsa", 0.0))] if n_attn > 0 else []
    row = float(a.get("common", 0.0)) + (max(kinds) if kinds else 0.0) + float(a.get("moe", 0.0))
    return (row * width + float(t.get("meta_req", 0.0)) * max(1, int(requests)) + float(t.get("headroom_fixed", 0.0))) / float(1 << 20)




def link_rates(text: Optional[str] = None) -> Dict[str, float]:
    """pf2b5k-1110 (Ae4): card name -> measured link GB/s from ``FLLIPER_FORMHP_PEER_CARDS`` (``name=..,link=..``; an entry without a name or without a
    link > 0 gives nothing -- the seed stays). Unparseable text gives {} (the seeds stand). Never raises."""
    try:
        raw = str(os.environ.get("FLLIPER_FORMHP_PEER_CARDS", "") if text is None else text or "").strip()
        if not raw:
            return {}
        from flliper.srt import formhp_topology as _topo

        cards = _topo.parse_peer_cards(raw, len([x for x in raw.split(";")]))
        return {str(c.name): float(c.link_gbs) for c in cards if str(c.name) in known_cards() and float(c.link_gbs) > 0.0}
    except Exception:  # noqa: BLE001 -- the seeds stand
        return {}


def rates(v100_free: Optional[Mapping[str, Any]] = None, live: bool = True) -> Dict[str, CardRates]:
    """Seeds with this boot's live updates folded in (``note_round``) and the V100 graph bench when given (``V100_GRAPH_ENV``). The V100 cards' ``free_mib`` is MEASURED:
    ``v100_free`` = the planning event's snapshot ``{card name: (free_mib, src, t_ns) | None}`` that the gate worker took ONCE in ``_plan_into`` (no ask here, ever); without a snapshot
    (the price after an episode, tests) the household's last reading (:func:`_v100_free`, no ask either). A V100 without a current figure keeps its row as an expert OWNER with
    ``free_mib`` 0.0 and goes into ``Rates.unmeasured``: no stage there, named once and then every 64th -- never planned on a seed (formhp-v100vramask-1110). pf2b5k-1110 (Ae1): the OWNER share of EVERY card (``note_owner``; the 5090 also via ``note_round``) replaces its seed once measured (src "G",
    ``owner_src`` "live"); (Ae4) the link rate of a card named in ``FLLIPER_FORMHP_PEER_CARDS`` replaces its seed."""
    out = Rates(base_rows())       # (478) a row for every card of the world
    out.unrated = frozenset(_RATE_CACHE["unrated"])
    for c in CARDS:                # (478) a card without a built-in row: its expert space is what the boot plan dealt it, the host's stays 0 (it is no swap partner of itself)
        if c not in SEED and c != HOST_CARD:
            a = _arena_mib(c)
            if a is not None:
                out[c] = dataclasses.replace(out[c], expert_mib=float(a))
    if out.unrated:
        RATES_STATS["said"] += 1
        if RATES_STATS["said"] % UNRATED_NAME_EVERY == 1:
            logger.warning("%s card(s) %s have NO measured layer times: planned on a START row (%s) -- the cut and the pace are a guess until the card is measured: %s [#%d]", MARK,
                           ", ".join(sorted(out.unrated)), ", ".join(f"{c} = the built-in row of {kind_ref(c)}" for c in sorted(out.unrated)), BENCH_HINT, RATES_STATS["said"])
    unm = set()
    for c in sorted(V100_CARDS):
        _V100_FREE_STATE["asks"] += 1
        m = _v100_free(c) if v100_free is None else v100_free.get(c)
        if m is None:
            unm.add(c)
            out[c] = dataclasses.replace(out[c], free_mib=0.0)
            _V100_FREE_STATE["unmeasured"] += 1
            if _V100_FREE_STATE["unmeasured"] % V100_UNMEASURED_NAME_EVERY == 1:
                logger.warning("%s V100 %s is no STAGE candidate in this plan (it stays an expert owner): no current free figure (no household / no answer of its NVML and no fresh board "
                               "word) -- the planner does not plan on a seed [#%d; asks %d, nvml %d, word7 %d]", MARK, c, _V100_FREE_STATE["unmeasured"], _V100_FREE_STATE["asks"],
                               _V100_FREE_STATE["nvml"], _V100_FREE_STATE["word7"])
            continue
        _V100_FREE_STATE[str(m[1])] = _V100_FREE_STATE.get(str(m[1]), 0) + 1
        out[c] = dataclasses.replace(out[c], free_mib=float(m[0]))
    out.unmeasured = frozenset(unm)
    vpaths = [x.strip() for x in str(os.environ.get(V100_GRAPH_ENV, "") or "").split(",") if x.strip()]
    if vpaths:
        out.update(v100_graph_rates(vpaths, out))
    for c, g in link_rates().items():
        out[c] = dataclasses.replace(out[c], link_gbps=float(g))
    if not live:
        return out                # (468) the boot's cut: seeds, links and the given snapshot only -- every rank process gets the same answer at any time
    with _LIVE_LOCK:
        live = dict(_LIVE)
    for c in list(out):
        v = live.get(f"{c}.moe_ms_per_row")
        if v is not None:
            out[c] = dataclasses.replace(out[c], moe_ms_per_row=float(v), src="G", owner_src="live")
    return out


def note_round(tokens: int, host_tier_ms: float, cold_compute_ms: float, cold_convert_ms: float) -> None:
    """One FORMHP-PREFILLCLOCK round of the 5090 (rank 0): the card's expert work per row into the 5090's owner rate (EWMA). Called right after the
    line is emitted (formhp_cold_stream.PrefillClock.end_window): a few float ops, no device read. Never raises."""
    try:
        t = int(tokens)
        if t < LIVE_MIN_ROWS:
            return
        v = (float(host_tier_ms) + float(cold_compute_ms) + float(cold_convert_ms)) / float(t)
        if not (v > 0.0 and math.isfinite(v)):
            return
        with _LIVE_LOCK:
            old = _LIVE.get(f"{HOST_CARD}.moe_ms_per_row")      # (478) the host card of the world (was the name "5090")
            _LIVE[f"{HOST_CARD}.moe_ms_per_row"] = v if old is None else (1.0 - LIVE_ALPHA) * old + LIVE_ALPHA * v
            _LIVE["rounds"] = _LIVE.get("rounds", 0.0) + 1.0
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_owner(card: str, ms_per_row: float) -> bool:
    """pf2b5k-1110 (Ae1): a card's MEASURED owner share (ms of its expert work per prompt row, all layers) -- the same input for every card (5090, 3080, V100;
    the key is the card name). The first value is taken as is, later ones fold in as an EWMA (``LIVE_ALPHA``), like ``note_round``. Fed from the side thread of
    the per-seat prefill fit (``formhp_class_cost.PrefillClock._fit_line``, FORMHP-PFSEAT-FIT, only a fit that passed its gate), never from the round path.
    ``rates()`` folds it in; the seeds stay only the start value. -> True when taken. Never raises."""
    try:
        c = str(card)
        v = float(ms_per_row)
        if c not in known_cards() or not (v > 0.0 and math.isfinite(v)):
            return False
        with _LIVE_LOCK:
            old = _LIVE.get(f"{c}.moe_ms_per_row")
            _LIVE[f"{c}.moe_ms_per_row"] = v if old is None else (1.0 - LIVE_ALPHA) * old + LIVE_ALPHA * v
            _LIVE[f"{c}.owner_n"] = _LIVE.get(f"{c}.owner_n", 0.0) + 1.0
        return True
    except Exception:  # noqa: BLE001 -- an instrument
        return False


def owner_ms_per_row(us_per_hit_row: float, fixed_us_per_window: float, *, layers: int, windows_per_row: float, hit_share: float = 1.0) -> float:
    """pf2b5k-1110 (Ae1): the PFSEAT fit's two numbers as the planner's owner share, ms per prompt row over all layers: ``(b x hit_share x L + a x W) / 1000``
    with b = us per hit row (per layer window), a = us per collected chunk window, W = collected chunk windows per prompt row (``PfPyClock.chunks`` / tokens: one
    window per layer and chunk, L / 2048 for 2048-row chunks). v100a 0.477 / 95 at 48 layers, 2048-row chunks -> 0.0251 ms per row = 103 ms per 4096 rows (the
    architect's figure). 0.0 when an input is unusable."""
    L, w = int(layers), float(windows_per_row)
    if L <= 0 or not (w > 0.0):
        return 0.0
    return (float(us_per_hit_row) * max(0.0, float(hit_share)) * L + float(fixed_us_per_window) * w) / 1000.0


def reset_for_tests() -> None:
    with _LIVE_LOCK:
        _LIVE.clear()
        _ROPE_CPU_NOTES.clear()
    _STATE.update(said=False, armed=False, episodes=0, failed=0, lines=0, no_qsa_said=set())
    _V100_FREE_STATE.update(asks=0, nvml=0, word7=0, unmeasured=0)
    _HOST_ROOM.update(boot=None, why="", tried=False, said=set())    # (474)
    _RATE_CACHE.update(key=None, rows=None, unrated=frozenset())      # (478)
    RATES_STATS.update(reads=0, rows=0, start=0, said=0)
    _ARENA.clear()
    global QSA_CAPABLE, _ROPE_STAGE1, _NO_STAGE, _EXEC_DENSE, _EXEC_FOLLOW, _BOOT_RANGES, _BOOT_WIDTH, _BOOT_CAPS, _PF2B_EXCLUDED
    _PF2B_EXCLUDED = types.MappingProxyType({})     # formhp-pf2brun-b5-3-1113: the exclusion set (3 ERRORs of a V100) is module state like the rest: a test that filled it left every later planner test without V100 stages
    _BOOT_RANGES = types.MappingProxyType({})
    _BOOT_WIDTH = None
    _BOOT_CAPS = types.MappingProxyType({})
    for _m in ("formhp_pf2b_calib", "formhp_pf2b_gain"):      # pf5l3-1113: the measured-gain calibration is planner state (it moves the verdict): a test that fed it left every later planner test with another verdict
        _mod = sys.modules.get(f"flliper.srt.{_m}")
        if _mod is not None and hasattr(_mod, "reset_for_tests"):
            _mod.reset_for_tests()
    _EXEC_DENSE = (False, "executor_copies")
    _EXEC_FOLLOW = (False, "executor_cannot_move_experts_to_stages")
    _NO_STAGE = types.MappingProxyType({})
    QSA_CAPABLE, _ROPE_STAGE1 = CUDA_CARDS, ROPE_STAGE1_DEFAULT


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the price
# ---------------------------------------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Stage:
    card: str
    l0: int
    l1: int
    attn: int

    @property
    def layers(self) -> int:
        return self.l1 - self.l0


class _StageModel:
    """``p_chunk_policy.StageModel``'s interface (``forward_ms(m_exec, m_real, prefix, eager)``) for one Form B stage: the dense of its range at the
    micro-batch's prefix + the card's owner share of the micro-batch's experts + receiving the hand-off."""

    def __init__(self, r: CardRates, fam: Sequence[bool], l0: int, l1: int, first: bool):
        self.r, self.l0, self.l1 = r, int(l0), int(l1)
        self.n_gdn = sum(1 for l in range(l0, l1) if not fam[l])
        self.n_attn = (l1 - l0) - self.n_gdn
        self.first = bool(first)
        self.name = r.name

    def dense_ms(self, m: int, prefix: int) -> float:
        return self.n_gdn * self.r.layer_ms(False, m, prefix) + self.n_attn * self.r.layer_ms(True, m, prefix)

    def forward_ms(self, m_exec: int, m_real: int, prefix: int, eager: bool) -> float:
        hand = 0.0 if self.first else float(m_real) * HC_ROW_BYTES / (self.r.link_gbps * 1e9) * 1e3
        # KV_OUT of this micro-batch's QSA layers over the card's link (P1: every card but the host; serial with the stage = the conservative side)
        return self.dense_ms(int(m_exec), int(prefix)) + self.r.moe_ms_per_row * float(m_real) + hand + kv_wire_ms(self.r, m_real, self.n_attn)


class _OwnerModel:
    """An owner without a stage (e.g. the V100 in S1): its expert work per micro-batch is a stage of the flow shop with no dense (it bounds the
    pace like any stage; it adds no latency to the fill beyond its own work)."""

    def __init__(self, r: CardRates):
        self.r = r
        self.name = r.name

    def forward_ms(self, m_exec: int, m_real: int, prefix: int, eager: bool) -> float:
        return self.r.moe_ms_per_row * float(m_real)


def micro_batches(rows: Sequence[int], width: int) -> List[int]:
    """The episode's micro-batches: every pass cut into ``width``-row pieces (a pass's tail may be smaller; passes stay whole units, their KV is
    allocated per pass)."""
    out: List[int] = []
    for r in rows:
        r = int(r)
        while r > 0:
            take = min(int(width), r)
            out.append(take)
            r -= take
    return out


def _makespan(mbs: Sequence[int], prefix0: int, models: Sequence[Any], inflight: int) -> float:
    try:
        from flliper.srt.pdflip import p_chunk_policy as _pcp

        w = max(mbs) if mbs else 1
        lim = _pcp.ChunkLimits(max_tokens=int(w), min_tokens=1, fixed_tokens=int(w), max_inflight=int(inflight))
        return float(_pcp.makespan_ms(list(mbs), int(prefix0), list(models), lim))
    except ImportError:  # pragma: no cover -- the same recursion, kept local for a stripped tree
        S = len(models)
        fin = [0.0] * S
        last: List[float] = []
        p = int(prefix0)
        for i, c in enumerate(mbs):
            prev = last[i - inflight] if i >= inflight else 0.0
            for s, st in enumerate(models):
                f = max(fin[s], prev) + st.forward_ms(int(c), int(c), p, True)
                fin[s] = f
                prev = f
            last.append(prev)
            p += int(c)
        return fin[-1] if S else 0.0


@dataclasses.dataclass
class StagePlan:
    verdict: str                      # "stages" (the pipeline beats PF2a) or "pf2a" (run as today)
    reason: str
    width: int
    micro_batches: int
    stages: List[Stage]
    steady_ms: float
    wall_ms: float
    pf2a_ms: float
    tokens: int
    prefix0: int
    bound: str
    swap_mib: Dict[str, float]
    need_mib: Dict[str, float]
    limit_mib: Dict[str, float]
    vram_ok: bool
    src: str
    busy_ms: Dict[str, float] = dataclasses.field(default_factory=dict)   # per card: dense of its range + owner share, per micro-batch
    no_qsa: Dict[str, str] = dataclasses.field(default_factory=dict)      # card -> why it takes no QSA layer in this episode (correctness only)
    qsa_cost: Dict[str, Dict[str, float]] = dataclasses.field(default_factory=dict)   # non-host card with QSA layers -> the priced cost items
    qsa_rate: Dict[str, str] = dataclasses.field(default_factory=dict)    # V100 card -> bench9 | stage
    dropped: Dict[str, str] = dataclasses.field(default_factory=dict)     # pf2bplan-1110: card -> why it was left out of the chain (no stage service / household cap / not in STAGE_CARDS)
    # pf2b5k-1110: what the plan stands on, named in the plan line
    chains: Dict[str, str] = dataclasses.field(default_factory=dict)      # Ae5: every chain checked ("5090+3080a+3080b+v100a" ...) -> its best priced tok/s ("-" = no cut fits)
    chain: str = ""                                                        # the chosen chain
    xfer_ms: Dict[str, float] = dataclasses.field(default_factory=dict)   # Ae4: per lane (card link / "5090" lane) the there-and-back transport ms of the episode (before the hidden half)
    xfer_wall_ms: float = 0.0                                              # what that adds to the wall (the half that is not hidden)
    host_credit_mib: float = 0.0                                           # Ae3: the 5090's dense credit (0 unless the executor releases the dense copies)
    credit_why: str = ""
    owner_src: Dict[str, str] = dataclasses.field(default_factory=dict)   # Ae1: card -> "seed" | "live" (the owner share's source)
    offer: Dict[str, str] = dataclasses.field(default_factory=dict)       # Ae2: card -> "free/ceiling/lend/src" of the household offer the plan read
    follow: Tuple[str, ...] = ()                                           # owner_follow: the stage cards that hand their experts of the OTHER stages' layers to those stages' cards
    follow_phi: float = 0.0                                                # owner_follow: the share of the experts that moves
    follow_short: str = ""                                                 # owner_follow: why a priced variant does not fit ("card N MiB over")
    follow_price: Optional[Tuple[float, Tuple[str, ...], float, str]] = None   # the best owner_follow alternative as a PRICE (tok/s, cards, phi, "fits" | shortfall) while it is not the plan
    traffic: Dict[str, Tuple[float, float, float]] = dataclasses.field(default_factory=dict)   # card -> (a, b, c) ms: a boundary activations / micro-batch, b owner (EP) hidden states / micro-batch, c weights per episode
    calib: float = 1.0                                                       # pf2b-pf5b-1113: the measured-gain calibration factor the verdict read (1.0 = none)
    end_repriced: int = 0                                                    # pf2b-prefill-1111 part 3: the actual prefix end the episode's need was re-sized to (0 = as planned)
    rope_stage: int = 1                                                      # (406) the staged-YaRN stage the plan was priced for (the CUDA stage cards' RoPE reserve, the V100's QSA)

    @property
    def tok_s(self) -> float:
        return self.tokens / self.wall_ms * 1e3 if self.wall_ms > 0 else 0.0

    @property
    def pf2a_tok_s(self) -> float:
        return self.tokens / self.pf2a_ms * 1e3 if self.pf2a_ms > 0 else 0.0

    @property
    def gain(self) -> float:
        return self.pf2a_ms / self.wall_ms - 1.0 if self.wall_ms > 0 else 0.0


def transport_ms(stages: Sequence[Stage], fam: Sequence[bool], swap: Mapping[str, float], rs: Mapping[str, "CardRates"], credit_mib: float = 0.0,
                 moved: Optional[Mapping[str, float]] = None) -> Tuple[float, Dict[str, float]]:
    """pf2b5k-1110 (Ae4): the episode's VRAM -> VRAM transports priced PER LINK (not at a fixed 20.45 GB/s): (wall ms, ms per lane, there AND back, before the hidden
    half). Per stage card: its expert places to the 5090 and back (2 x swap) over ITS link (``rs[c].link_gbps``: PEER_CARDS / measured rate) plus, for a card with
    no P2P dense path (the V100, behind the other driver), the dense weights of its range to the card; the 5090's own lane carries every swap both ways, the V100's
    dense, and -- when the executor released them (``credit_mib`` > 0) -- the reload of the dense copies at the end. The links run in parallel: the slowest lane
    counts, half of it hidden under the other stages' work (the old rule). Only 3080 swaps and no credit: the same number as the fixed price was."""
    dense = dense_mib_by_card(stages, fam)
    lanes: Dict[str, float] = {}
    host_mib = 0.0
    for c in dict.fromkeys(st.card for st in stages if st.layers > 0):
        if c == HOST_CARD or c not in rs:
            continue
        mib = 2.0 * (float(swap.get(c, 0.0)) + float((moved or {}).get(c, 0.0))) + (dense.get(c, 0.0) if c in V100_CARDS else 0.0)
        host_mib += mib
        lanes[c] = mib * (1 << 20) / (max(1e-3, rs[c].link_gbps) * 1e9) * 1e3
    if credit_mib > 0.0:
        host_mib += float(credit_mib)   # the reload of what the executor released (the dense of ALL other cards' layers)
    if HOST_CARD in rs:
        lanes[HOST_CARD] = host_mib * (1 << 20) / (max(1e-3, rs[HOST_CARD].link_gbps) * 1e9) * 1e3
    wall = 0.5 * max(lanes.values()) if len(lanes) > 0 else 0.0
    return wall, lanes


def traffic_parts(stages: Sequence[Stage], W: int, rs: Mapping[str, "CardRates"], lanes: Mapping[str, float]) -> Dict[str, Tuple[float, float, float]]:
    """pf2b5k-1110: the three kinds of inter-card traffic per card, kept APART (never pooled):
    (a) pipeline boundary: the HC activations a stage card receives per micro-batch (hidden x rows x bytes over its link; the first stage has none), ms per micro-batch;
    (b) owner / EP: the hidden states to the experts the card holds, per layer -- the measured owner share (``moe_ms_per_row`` x rows), ms per micro-batch;
    (c) weights per episode: dense there / expert places back (``transport_ms`` lanes, there AND back), ms per episode.
    -> card -> (a, b, c); a card with no stage still has (b)."""
    live = [(i, st) for i, st in enumerate(stages) if st.layers > 0]
    first_idx = live[0][0] if live else -1
    has_in = {st.card for i, st in live if i != first_idx}   # a card receives a hand-off at every segment but the first of the episode
    out: Dict[str, Tuple[float, float, float]] = {}
    for c in dict.fromkeys([st.card for _i, st in live] + [o for o in OWNERS if o in rs]):
        if c not in rs:
            continue
        a = float(W) * HC_ROW_BYTES / (max(1e-3, rs[c].link_gbps) * 1e9) * 1e3 if c in has_in else 0.0
        out[c] = (a, float(rs[c].moe_ms_per_row) * float(W), float(lanes.get(c, 0.0)))
    return out


def _follow_variant(sp: "StagePlan", F: Sequence[str], rows: Sequence[int], prefix0: int, W: int, mbs: Sequence[int], fam: Sequence[bool], rs: Mapping[str, "CardRates"],
                    requests: int, reserve_mib: Optional[Mapping[str, float]], pm: int, phi: float = 1.0) -> Optional["StagePlan"]:
    """pf2b5k-1110: the plan ``sp`` (its cut stays) priced with ``owner_follow`` for the cards ``F``: such a card hands its OWN experts of the layers of the other stages to
    those stages' cards for the episode. Per card c in F (n_c of L layers, e_c = its expert space): its owner share (b) becomes ``m_c x n_c / L`` (the layers it runs
    itself are local; the others' experts are no longer asked over the link); every stage card s that receives c's experts of its layers does that work at ITS OWN
    efficiency (ms per row and MiB of its experts; a card with no expert space of its own -- the 5090 -- at the 3080a's) and needs the MiB (``extra_need``); c is relieved
    of ``moved_c = e_c (L - n_c) / L`` MiB (its free grows by that, the place swap of the same card shrinks), and ``2 x moved_c`` crosses c's link (c, weights). The
    cut is NOT re-optimised for the variant (named limit). ``phi`` = the share of those experts that moves (1 = all; the heat is not known per expert, so the
    effect on (b) is proportional -- the conservative side, the hottest experts would give more). The variant is returned PRICED whether or not it fits
    (``vram_ok``; ``vram_short`` names the worst card and its shortfall); None = not priceable (no expert space known)."""
    L = len(fam)
    live = [st for st in sp.stages if st.layers > 0]
    n_by: Dict[str, int] = {}
    for st in live:
        n_by[st.card] = n_by.get(st.card, 0) + st.layers
    Fv = [c for c in F if c in n_by and c != HOST_CARD and rs[c].expert_mib > 0.0]
    if not Fv:
        return None
    ref = next((rs[c] for c in SWAP_CARDS if c in rs and rs[c].expert_mib > 0.0), None)      # (478) the world's CUDA partners (was the 3080 pair by name)
    ref_eff = (ref.moe_ms_per_row / ref.expert_mib) if ref is not None else 0.0

    def eff(c: str) -> float:
        r = rs[c]
        return (r.moe_ms_per_row / r.expert_mib) if r.expert_mib > 0.0 else ref_eff

    phi = max(0.0, min(1.0, float(phi)))
    moved = {c: phi * rs[c].expert_mib * (L - n_by[c]) / float(L) for c in Fv}
    m2 = {c: float(rs[c].moe_ms_per_row) * ((1.0 - phi * (L - n_by[c]) / float(L)) if c in Fv else 1.0) for c in rs}
    extra: Dict[str, float] = {}
    for s_, n_s in n_by.items():
        add_ms = sum(phi * rs[c].expert_mib * n_s / float(L) * eff(s_) for c in Fv if c != s_)
        m2[s_] = m2.get(s_, 0.0) + add_ms
        extra[s_] = sum(phi * rs[c].expert_mib * n_s / float(L) for c in Fv if c != s_)
    rs2 = {c: dataclasses.replace(r, moe_ms_per_row=m2[c]) for c, r in rs.items()}
    tokens = int(sum(int(x) for x in rows))
    off2 = {c: _offer_for(c, rs[c]) for c in rs if c != HOST_CARD}
    for c in Fv:
        off2[c] = dataclasses.replace(off2[c], free_mib=float(off2[c].free_mib) + moved[c])
    prev_off, prev_x = getattr(_CTX, "offers", None), getattr(_CTX, "extra_need", None)
    _CTX.offers, _CTX.extra_need = off2, extra
    try:
        need, limit, swap, ok = vram(sp.stages, W, prefix0 + tokens, requests, fam, rs2, len(live), reserve_mib, episode_tokens=tokens)
        credit, credit_why = host_dense_credit(sp.stages, fam)
        xw, lanes = transport_ms(sp.stages, fam, swap, rs2, credit, moved=moved)
    finally:
        _CTX.offers, _CTX.extra_need = prev_off, prev_x
    short = max(((need[c] - limit[c], c) for c in need), default=(0.0, ""))
    xw = xw if len(live) > 1 else 0.0
    owners_only = [_OwnerModel(rs2[c]) for c in OWNERS if c not in n_by and c in rs2]
    models = [_StageModel(rs2[st.card], fam, st.l0, st.l1, k == 0) for k, st in enumerate(live)] + owners_only
    wall = _makespan(mbs, prefix0, models, IN_FLIGHT * len(live))
    wall += max([kv_in_ms(rs2[c], na, prefix0) for c, na in _card_attn(live).items() if c in rs2] + [0.0]) + xw
    busy = {m.name: m.forward_ms(W, W, pm, False) for m in models}
    bound = max(models, key=lambda m: m.forward_ms(W, W, pm, False))
    return dataclasses.replace(sp, wall_ms=wall, steady_ms=busy[bound.name], bound=bound.name, busy_ms=busy, swap_mib=swap, need_mib=need, limit_mib=limit,
                               vram_ok=ok, xfer_ms=lanes, xfer_wall_ms=xw, host_credit_mib=credit, credit_why=credit_why, follow=tuple(Fv), follow_phi=phi,
                               follow_short=("" if ok else f"{short[1]} {short[0]:.0f} MiB over"),
                               traffic=traffic_parts(sp.stages, W, rs2, lanes))


def inbox_mib(width: int) -> float:
    """One segment's hand-off inbox: HANDOFF_DEPTH slots of the HC stream + argument block."""
    return HANDOFF_DEPTH * (float(width) * HC_ROW_BYTES + 4096.0) / (1 << 20)


def exchange_area_mib(width: int, senders: int) -> float:
    """A non-5090 stage card's multi-sender exchange areas as :func:`vram` prices them (request windows of the other senders + its partial
    inbox) -- with its hand-off inboxes the share of its need that IS its PF2b region (formhp_pf2b_exec._book folds the region's real layout
    bytes into the ONE ask instead of this price)."""
    others = max(0, int(senders) - 1)
    return others * EXCHANGE_DEPTH * REQ_SLOT_MIB * max(1.0, float(width) / 2048.0) + (len(OWNERS) - 1) * EXCHANGE_DEPTH * REQ_SLOT_MIB / 2.0


def priced_region_mib(stages: Sequence[Stage], width: int) -> Dict[str, float]:
    """card -> the MiB of its planner need that stands for its PF2b region (exchange areas + hand-off inboxes of :func:`vram`; the 5090: its
    hand-off inboxes). ``senders`` = the cards with layers, as :func:`plan` calls :func:`vram`."""
    live = [(i, st) for i, st in enumerate(stages) if st.layers > 0]
    if not live:
        return {}
    first_idx = live[0][0]
    senders = len({st.card for _i, st in live})
    out: Dict[str, float] = {}
    for i, st in live:
        n_in = 1 if i != first_idx else 0
        out[st.card] = out.get(st.card, 0.0) + n_in * inbox_mib(width)
    for c in list(out):
        if c != HOST_CARD:
            out[c] += exchange_area_mib(width, senders)
    return out


#: the planning call's household caps (``plan(cap_mib=...)``) live in the per-THREAD planning context ``_CTX.cap`` (also for the segment search's
#: own vram checks): the gate's worker (with the caps) and the stages worker (without) may plan at the same time and must not reset each other's
#: (review B2 09.11.: a module global lost the gate plan's caps -> a cut the household refuses -> a lost episode)


def dense_mib_by_card(stages: Sequence[Stage], fam: Sequence[bool]) -> Dict[str, float]:
    """card -> the MiB of dense weights of ALL its layers (bf16, ``QSA_W_MIB`` / ``GDN_W_MIB``); the 5090 is not listed."""
    out: Dict[str, float] = {}
    for st in stages:
        if st.layers > 0 and st.card != HOST_CARD:
            out[st.card] = out.get(st.card, 0.0) + sum(QSA_W_MIB if fam[l] else GDN_W_MIB for l in range(st.l0, st.l1))
    return out


def host_dense_credit(stages: Sequence[Stage], fam: Sequence[bool]) -> Tuple[float, str]:
    """pf2b5k-1110 (Ae3): (MiB, why) the 5090's room grows by the dense weights of the layers that sit on OTHER cards -- only when the executor really releases
    them per episode and reloads them after it (``exec_releases_dense`` / ``plan(dense_release=)``). Otherwise 0 and the reason is named (``executor_copies``:
    the swap build COPIES the dense weights, the 5090 keeps them -- crediting them would book room that does not exist)."""
    ok, why = _dense_release_now()
    if not ok:
        return 0.0, why
    return float(sum(dense_mib_by_card(stages, fam).values())), why


def vram(stages: Sequence[Stage], width: int, prefix_end: int, requests: int, fam: Sequence[bool], rs: Mapping[str, CardRates],
         senders: int, reserve_mib: Optional[Mapping[str, float]] = None, episode_tokens: int = 0,
         cap_mib: Optional[Mapping[str, float]] = None) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], bool]:
    """(need, limit, swap) MiB per card and whether the episode fits, aggregated over a card's SEGMENTS (a card may own several). A non-5090
    card needs: the dense weights of all its layers, the computing micro-batch's transients + the persistent rows in flight (once), QSA prefix
    staging (ring of 2 layers, when it holds any QSA layer), GDN state per layer and request, the request areas of the OTHER senders, its own
    partial inbox, and one hand-off inbox per segment that is not the first of the episode. Its limit = free above the plan line + the swap
    ceiling of its expert space (P2P cards only) - the user reserve. The 5090 takes every swapped MiB and its own hand-off inboxes into the
    room its own micro-batch leaves."""
    need: Dict[str, float] = {}
    limit: Dict[str, float] = {}
    swap: Dict[str, float] = {}
    res = dict(reserve_mib or {})
    live = [(i, st) for i, st in enumerate(stages) if st.layers > 0]
    first_idx = live[0][0] if live else -1
    by_card: Dict[str, List[Tuple[int, Stage]]] = {}
    for i, st in live:
        by_card.setdefault(st.card, []).append((i, st))
    host_inbox = 0.0
    extra_need = getattr(_CTX, "extra_need", None) or {}
    for c, segs in by_card.items():
        n_in = sum(1 for i, _st in segs if i != first_idx)
        if c == HOST_CARD:
            host_inbox = n_in * inbox_mib(width)
            continue
        r = rs[c]
        w = sum(QSA_W_MIB if fam[l] else GDN_W_MIB for _i, st in segs for l in range(st.l0, st.l1))
        n_attn = sum(st.attn for _i, st in segs)
        n_lay = sum(st.layers for _i, st in segs)
        tr = _transient_mib(c, width, requests, n_attn, n_lay) + PERSIST_MIB_PER_ROW * width * IN_FLIGHT
        # a V100 does not stage the prefix (it HOLDS it, below); the CUDA cards stage with a ring of 2 layers
        stg = (STAGE_RING_LAYERS * STAGE_KIB_PER_PREFIX_TOKEN * float(prefix_end) / 1024.0) if (n_attn > 0 and c not in V100_CARDS) else 0.0
        # pf2b-prefill-1111 part 2 review A2: the CUDA stage's own RoPE cache (filled at the ARM, not swapped) -- per QSA layer over the
        # VRAM-RESIDENT rows only (rope_resident_rows: under ropeuvm2 the deep unfilled tail is host RAM, not VRAM)
        # (406) a staged-YaRN stage >= 2: the reserve is a PREFIX fill up to the stage's row offset + the prefix end (rope_extra_rows) -- the blocks of
        # the stages below lie on the card as well and are booked with it
        _rx = rope_extra_rows(int(getattr(_CTX, "rope_stage", 1) or 1))
        rope = (n_attn * rope_resident_rows(prefix_end + _rx, card=c) * STAGE_ROPE_BYTES_PER_TOKEN / (1 << 20)) if (n_attn > 0 and c not in V100_CARDS) else 0.0
        gdn = (n_lay - n_attn) * GDN_STATE_MIB * max(1, int(requests))
        # S1f home mirror (formhp_pf2b_mirror): the QSA layers' episode cells + the indexer keys of prefix + episode on the stage card
        # + V1 KV_IN: the cached prefix's cells of those layers (prefix at the episode start = prefix_end - episode)
        pre0 = max(0.0, float(prefix_end) - float(episode_tokens))
        if c in V100_CARDS:
            # a V100 QSA layer holds fp16 K / V of the whole prefix end + its KV_IN receive buffer; once per card the RoPE table (per episode, never
            # at boot) and the select workspace (design §5.3) -- the 1088 + 64 B mirror is the CUDA cards' int8 cells, not what the V100 holds
            mir = sum(v100_qsa_items(n_attn, prefix_end, episode_tokens, requests).values())
        else:
            mir = n_attn * ((float(episode_tokens) + pre0) * MIRROR_CELL_BYTES + float(prefix_end) * MIRROR_KEY_BYTES) / (1 << 20)
        xch = exchange_area_mib(width, senders)
        n = w + tr + stg + rope + gdn + xch + n_in * inbox_mib(width) + mir + float(extra_need.get(c, 0.0))   # owner_follow: the experts that land here (``_follow_variant``)
        # pf2b5k-1110 (Ae2): free, ceiling and lend path of the card are what the Hauptverteiler OFFERS (``_offer_for``: the household reading of the planning
        # event; the seeds only without a reading) -- never a fixed card list; the household's plan line already holds the user reserve
        off = _offer_for(c, r)
        free = max(0.0, float(off.free_mib))
        sw_cap = off.swap_mib
        lim = free + sw_cap - (float(res.get(c, 0.0)) if off.src == "seed" else 0.0)
        need[c], limit[c] = n, lim
        swap[c] = max(0.0, n - free) if sw_cap > 0.0 else 0.0
    host_room = host_room_mib()[0] - HOST_TRANSIENT_MIB_PER_ROW * width - PERSIST_MIB_PER_ROW * width * IN_FLIGHT * max(1, len(live))
    need[HOST_CARD] = sum(v for c, v in swap.items() if host_takes_swap(c)) + host_inbox + float(extra_need.get(HOST_CARD, 0.0))   # (447) not a V100's lent rows
    credit, _why = host_dense_credit(stages, fam)
    limit[HOST_CARD] = host_room - float(res.get(HOST_CARD, 0.0)) + credit
    for c, m in (cap_mib if cap_mib is not None else getattr(_CTX, "cap", None) or {}).items():   # the household's last word (book.cover_caps)
        if c in limit:
            limit[c] = min(limit[c], float(m))
    ok = all(need[c] <= limit[c] for c in need)
    return need, limit, swap, ok


def reprice_end(plan: "StagePlan", prefix_end: int, *, requests: int = 1, tol: int = 2048, rs: Optional[Mapping[str, CardRates]] = None,
                offers: Optional[Mapping[str, Any]] = None, cap_mib: Optional[Mapping[str, float]] = None,
                reserve_mib: Optional[Mapping[str, float]] = None) -> Tuple[Optional["StagePlan"], str]:
    """pf2b-prefill-1111 part 3: (plan, "") with the episode's need re-sized to its ACTUAL prefix end, or (None, reason) when it no longer fits.

    The gate prices an episode at the planning event with the rows known THEN; the executor starts it later, often with more rows (boot int9
    065038, episodes 25/46: 'V100 QSA planned for a prefix end 43831, the episode ends at 55799'). The ARM already carries the actual max_ctx
    (formhp_pf2b_exec), but the booking asks plan.need_mib -- sized for the smaller end -- so the V100's KV hold was short and the precheck
    refused the whole episode. This re-runs ONLY the end-dependent sizing (vram: the CUDA staging ring, the mirror cells, the V100 KV hold,
    the stage RoPE cache) at the actual end over the SAME cut, with the household's current offer and caps -- pure O(stages), no second
    120-order search, no device access, callable on the executor's event. The cut, the wall and the verdict stay as priced (more tokens
    amortize the fill, the ratio does not get worse); ``end_repriced`` names the new end. ``requests`` = the count the ARM sizes its pages for
    (the planned count; a batch with MORE requests is the precheck's own refusal). No re-size needed (end within tol, or no stages): the plan
    itself comes back unchanged."""
    if getattr(plan, "verdict", "") != "stages":
        return plan, ""
    pre0 = int(getattr(plan, "prefix0", 0) or 0)
    planned = pre0 + int(getattr(plan, "tokens", 0) or 0)
    end = int(prefix_end)
    if planned <= 0 or end <= planned + int(tol):
        return plan, ""
    fam = list(families())
    rs = dict(rs) if rs is not None else rates()
    live = [st for st in plan.stages if st.layers > 0]
    prev_off, prev_rs = getattr(_CTX, "offers", None), getattr(_CTX, "rope_stage", None)
    _CTX.offers = dict(offers) if offers else None
    prev_hr, _CTX.host_room = getattr(_CTX, "host_room", None), (_host_room_live() if offers else None)   # (474)
    _CTX.rope_stage = max(1, int(getattr(plan, "rope_stage", 1) or 1))          # (406) the stage the plan was priced for
    try:
        need, limit, swap, ok = vram(plan.stages, int(plan.width), end, max(1, int(requests)), fam, rs, len(live), reserve_mib,
                                     episode_tokens=end - pre0, cap_mib=cap_mib)
    finally:
        _CTX.offers, _CTX.rope_stage, _CTX.host_room = prev_off, prev_rs, prev_hr
    # D2 (review to 787a436596): ``not ok`` is no refusal here either -- the re-priced plan comes BACK with its figures
    # (need/limit/swap at the actual end, vram_ok = ok), the booking of the episode decides at the Hauptverteiler. The short is named in the
    # reason so it is never silent. None stays only for "nothing to re-size" early returns above.
    over = ", ".join(f"{c}: need {need[c]:.0f} > limit {limit[c]:.0f} MiB" for c in sorted(need) if need[c] > limit[c])
    new = dataclasses.replace(plan, tokens=end - pre0, need_mib=need, limit_mib=limit, swap_mib=swap, vram_ok=bool(ok), end_repriced=end)
    return new, ("" if ok else f"episode end {end} over the planned {planned}: re-priced at the actual end, {over}")


class _Prefix(list):
    """A card's prefix sums of per-layer weight (+ state / KV hold) in MiB; ``fixed_qsa`` = the once-per-card items a range pays only when it holds a
    QSA layer (a V100's RoPE table and select workspace)."""

    fixed_qsa: float = 0.0


def _range_ok(card: str, fam: Sequence[bool], l0: int, l1: int, wpre: Optional[Mapping[str, Sequence[float]]] = None,
              wbudget: Optional[Mapping[str, float]] = None, no_qsa: Optional[frozenset] = None) -> bool:
    """May ``card`` own layers [l0, l1)? A card in the plan's no-QSA set (correctness: capability / YaRN / image, see :func:`no_qsa_reasons`) takes
    no QSA layer; a V100 never a PLE layer; the range's weights (+ state, + the V100's KV hold) must fit the card's weight budget. A QSA layer on a
    capable V100 is NOT excluded by its rate -- it is priced."""
    nq = no_qsa if no_qsa is not None else _no_qsa_now()
    if card in nq and any(fam[l] for l in range(l0, l1)):
        return False
    if not _ple_free(card, l0, l1):
        return False
    pin = _BOOT_RANGES.get(card)
    if pin is not None:
        # pf2bspec-b2-1113: a boot-captured card has ONE range. Exactly that range passes the SERVICE rules above and is NOT held to the weight budget (room is no refusal
        # reason, decision 11.11.: the need rides on the plan and the booking asks the Hauptverteiler); any other range is refused (the graphs are for that one)
        return (int(l0), int(l1)) == pin
    if wpre is not None and wbudget is not None and card in wbudget:
        extra = getattr(wpre[card], "fixed_qsa", 0.0) if any(fam[l] for l in range(l0, l1)) else 0.0
        return (wpre[card][l1] - wpre[card][l0]) + extra <= wbudget[card]
    return True


def weight_budget(rs: Mapping[str, CardRates], width: int, prefix_end: int, requests: int, senders: int,
                  reserve_mib: Optional[Mapping[str, float]] = None, episode_tokens: int = 0) -> Tuple[Dict[str, float], Dict[str, List[float]], List[bool]]:
    """Per stage card the MiB its range's weights + GDN state may take (``vram``'s rule as a DP constraint): its limit (free above the plan line
    + swap ceiling - user reserve; a swap card at most its even share of the 5090 room) minus the range-independent needs (transients of the
    computing micro-batch + persistent rows, QSA staging ring, exchange areas). Returns (budget, per-card prefix sums of weight + state
    per layer, the layer families)."""
    fam = list(families())
    res = dict(reserve_mib or {})
    # pf2b5k-1110 (Ae2): the cards that may give places away are the ones whose OFFER says so (lend path + ceiling), not a fixed list
    swap_cards = [c for c in rs if c != HOST_CARD and _offer_for(c, rs[c]).swap_mib > 0.0 and host_takes_swap(c)]   # (447) the cards whose experts the 5090's room takes
    host_room = host_room_mib()[0] - HOST_TRANSIENT_MIB_PER_ROW * width - PERSIST_MIB_PER_ROW * width * IN_FLIGHT * max(1, senders) \
        - float(res.get(HOST_CARD, 0.0)) - inbox_mib(width)   # the 5090's own hand-off inbox (vram() charges it to the same room)
    if _dense_release_now()[0]:   # Ae3: the credit depends on the cut (unknown here) -- the model's whole dense weight is the bound; vram() charges the exact credit
        host_room += float(sum(QSA_W_MIB if f else GDN_W_MIB for f in fam))
    others = max(0, int(senders) - 1)
    budget: Dict[str, float] = {}
    wpre: Dict[str, List[float]] = {}
    for c, r in rs.items():
        if c == HOST_CARD:
            continue
        off = _offer_for(c, r)
        free = max(0.0, float(off.free_mib))
        if off.swap_mib > 0.0 and not host_takes_swap(c):
            lim = free + off.swap_mib        # (447) a V100's lent rows are its own (form copies): its ceiling, no share of the 5090 room
        else:
            lim = free + (min(off.swap_mib, max(0.0, host_room) / max(1, len(swap_cards))) if off.swap_mib > 0.0 else 0.0)   # the offer's ceiling already holds a releasable card's lend yield (room_ceiling_mib)
        lim -= float(res.get(c, 0.0)) if off.src == "seed" else 0.0
        fixed = _transient_mib(c, width, requests, 1, 2) + PERSIST_MIB_PER_ROW * width * IN_FLIGHT    # both layer kinds (the cut is not known yet): the larger part (reported table, else the seed)
        if c not in V100_CARDS:   # a V100 does not stage the prefix, it holds it (per QSA layer in ``wpre``, per card in ``wpre[c].fixed_qsa``)
            fixed += STAGE_RING_LAYERS * STAGE_KIB_PER_PREFIX_TOKEN * float(prefix_end) / 1024.0
        fixed += others * EXCHANGE_DEPTH * REQ_SLOT_MIB * max(1.0, width / 2048.0) + (len(OWNERS) - 1) * EXCHANGE_DEPTH * REQ_SLOT_MIB / 2.0
        fixed += inbox_mib(width)   # its (first) segment's hand-off inbox; further segments are charged by refine_segments
        budget[c] = lim - fixed
        acc, a = _Prefix([0.0]), 0.0
        if c in V100_CARDS:   # RoPE table + select workspace: once per card, charged only to a range that holds a QSA layer (``_range_ok`` / ``fits``)
            it0 = v100_qsa_items(1, prefix_end, episode_tokens, requests)
            acc.fixed_qsa = it0["rope"] + it0["select"]
        for l in range(len(fam)):
            # per layer: weights + GDN state, or for a QSA layer weights + its home mirror (episode cells + indexer keys, formhp_pf2b_mirror); on a V100
            # the fp16 K / V hold of the prefix end + the KV_IN receive buffer (``v100_qsa_items`` without its per-card items)
            if c in V100_CARDS:
                it = v100_qsa_items(1, prefix_end, episode_tokens, requests)
                mir = it["kv"] + it["kv_in"]
            else:
                mir = ((float(episode_tokens) + max(0.0, float(prefix_end) - float(episode_tokens))) * MIRROR_CELL_BYTES
                       + float(prefix_end) * MIRROR_KEY_BYTES) / (1 << 20)
            a += (QSA_W_MIB + mir if fam[l] else GDN_W_MIB + GDN_STATE_MIB * max(1, int(requests)))
            acc.append(a)
        wpre[c] = acc
    return budget, wpre, fam


def best_partition(order: Sequence[str], pre: Mapping[str, Sequence[float]], fam: Sequence[bool], moe: Mapping[str, float],
                   layers: int, require_all: bool = True, wpre: Optional[Mapping[str, Sequence[float]]] = None,
                   wbudget: Optional[Mapping[str, float]] = None, ok_cache: Optional[Dict[Any, Any]] = None) -> Tuple[float, Tuple[int, ...]]:
    """The cut of the layers into ``len(order)`` contiguous ranges (in ``order``) that minimizes the busiest card's TOTAL load per micro-batch
    (dense of its range + its owner share of the experts, the card with more expert work gets fewer dense layers) --
    the linear-partition DP, O(stages x layers^2). ``require_all``: every card holds at least one layer (five stages, one per card); a
    card in the plan's no-QSA set (:func:`no_qsa_reasons`) never holds a QSA layer. Returns (pace, cuts) or (inf, ()) when no cut fits the rules."""
    S = len(order)
    INF = math.inf
    lo = 1 if require_all else 0
    # formhp-pf2brun-b5-3-1113 (PH2B5): ``_range_ok(card, i, j)`` is the same answer for every ORDER of one ranking (the card, the range, the budget and the exclusions do not depend on the
    # order): the profile of a 5-card plan (cProfile, 26880 tokens) was 754784 calls = 1.9 of 3.0 s. ``ok_cache`` (one dict per ranking, made by the caller) answers each (card, i, j) once.
    # The same holds for the DP ROWS: row k depends on the cards ``order[:k]`` only (and on whether it is the last row), so orders that share their first k cards share row k -- the same dict
    # (keys ``(card, i, j)`` for the range table, ``(order[:k], last)`` for the rows; rows are never changed once made) answers them. Same cuts, same pace, fewer repeats.
    ok = ok_cache if ok_cache is not None else {}
    dp = [[INF] * (layers + 1) for _ in range(S + 1)]
    arg = [[-1] * (layers + 1) for _ in range(S + 1)]
    dp[0][0] = 0.0
    for k in range(1, S + 1):
        c = order[k - 1]
        last = k == S
        row_key = (tuple(order[:k]), last)
        hit = ok.get(row_key) if ok_cache is not None else None
        if hit is not None:
            dp[k], arg[k] = hit
            continue
        for j in range(layers + 1):
            if last and j != layers:
                continue
            best, bi = INF, -1
            for i in range(0, j - lo + 1):
                if dp[k - 1][i] == INF:
                    continue
                if j > i:
                    okv = ok.get((c, i, j))
                    if okv is None:
                        okv = ok[(c, i, j)] = _range_ok(c, fam, i, j, wpre, wbudget)
                    if not okv:
                        continue
                busy = (pre[c][j] - pre[c][i]) + moe[c]
                v = max(dp[k - 1][i], busy)
                if v < best:
                    best, bi = v, i
            dp[k][j], arg[k][j] = best, bi
        if ok_cache is not None:
            ok[row_key] = (dp[k], arg[k])
    if dp[S][layers] == INF:
        return INF, ()
    cuts, j = [], layers
    for k in range(S, 0, -1):
        i = arg[k][j]
        cuts.append(i)
        j = i
    cuts = list(reversed(cuts))[1:]   # drop the leading 0
    return dp[S][layers], tuple(cuts)


def segments_of(own: Sequence[str], fam: Sequence[bool]) -> List[Stage]:
    out: List[Stage] = []
    l0 = 0
    for l in range(1, len(own) + 1):
        if l == len(own) or own[l] != own[l0]:
            out.append(Stage(own[l0], l0, l, sum(1 for x in range(l0, l) if fam[x])))
            l0 = l
    return out


def _handoff_ms(a: str, b: str, width: int, rs: Mapping[str, CardRates]) -> float:
    link = max(1e-3, min(rs[a].link_gbps, rs[b].link_gbps))
    fix = HANDOFF_FIX_MS["bar1"] if (a in V100_CARDS or b in V100_CARDS) else HANDOFF_FIX_MS["p2p"]
    return (float(width) * HC_ROW_BYTES + 4096.0) / (link * 1e9) * 1e3 + fix


def segment_estimate(own: Sequence[str], fam: Sequence[bool], rs: Mapping[str, CardRates], width: int, prefix: int, n_mb: int,
                     moe: Mapping[str, float], prefix0: int = 0) -> Tuple[float, float, Dict[str, float], int]:
    """(estimated wall, pace, busy per card, segments) of a per-layer card assignment, the DIAGONAL model of formhp_pf2b_program.compose: a card
    runs its items (segment, group) in order g + s, so a micro-batch group crosses S segments in S steps of the pace: wall ~ (n_mb + IN_FLIGHT x
    (S - 1)) x pace + the hand-off latencies along the path (link time + fixed latency per boundary). The pace = the busiest card's dense + owner
    share, or a card's LINK if its hand-offs (in + out) plus the KV_OUT of its QSA layers exceed it (each hand-off moves the HC stream + argument
    block; planner P1: KV_OUT / KV_IN cross the link on every card but the 5090). KV_IN of the cached prefix (``prefix0``) is a fill-time latency, once: the maximum over the cards (parallel links)."""
    segs = segments_of(own, fam)
    busy = {c: moe.get(c, 0.0) for c in rs}
    for l, c in enumerate(own):
        busy[c] = busy.get(c, 0.0) + rs[c].layer_ms(fam[l], width, prefix)
    link = {c: 0.0 for c in rs}
    lat = 0.0
    for a, b in zip(segs, segs[1:]):
        t = _handoff_ms(a.card, b.card, width, rs)
        lat += t
        link[a.card] += t
        link[b.card] += t
    fill = [0.0]
    for c in set(own):
        na = sum(1 for l, x in enumerate(own) if x == c and fam[l])
        link[c] += kv_wire_ms(rs[c], width, na)
        fill.append(kv_in_ms(rs[c], na, prefix0))
    lat += max(fill)   # KV_IN: every card fills over its OWN link, in parallel -> the slowest card (as the flow-shop wall in :func:`_plan`; review B4)
    pace = max(max(busy.values()), max(link.values()))
    wall = (n_mb + IN_FLIGHT * (len(segs) - 1)) * pace + lat
    return wall, pace, busy, len(segs)


def refine_segments(own: List[str], fam: Sequence[bool], rs: Mapping[str, CardRates], width: int, prefix: int, n_mb: int,
                    moe: Mapping[str, float], wpre: Mapping[str, Sequence[float]], wbudget: Mapping[str, float],
                    allowed: Sequence[str], prefix0: int = 0) -> List[str]:
    """Local search from a contiguous cut: move a run of 1..4 layers of the BUSIEST card to another card, or a run into the card of its
    neighbouring segment (merge), keep the best estimated wall (``segment_estimate``) until nothing improves. Rules: a card in the plan's no-QSA
    set (:func:`no_qsa_reasons`) takes no QSA layer; a card's layers (weights + GDN state) plus one hand-off inbox per extra segment must fit its weight budget."""
    def fits(o: Sequence[str]) -> bool:
        segs = segments_of(o, fam)
        per: Dict[str, float] = {}
        nseg: Dict[str, int] = {}
        holds_qsa = set()
        for st in segs:
            per[st.card] = per.get(st.card, 0.0) + (wpre[st.card][st.l1] - wpre[st.card][st.l0] if st.card in wpre else 0.0)
            nseg[st.card] = nseg.get(st.card, 0) + 1
            if st.attn > 0:
                holds_qsa.add(st.card)
        for c in holds_qsa:   # a V100's once-per-card QSA items (RoPE table, select workspace)
            if c in wpre:
                per[c] += getattr(wpre[c], "fixed_qsa", 0.0)
        for c, w in per.items():
            if c in wbudget and w + (nseg[c] - 1) * inbox_mib(width) > wbudget[c]:
                return False
        return True

    cur = list(own)
    best = segment_estimate(cur, fam, rs, width, prefix, n_mb, moe, prefix0)[0]
    L = len(cur)
    nq = _no_qsa_now()
    for _ in range(SEG_MAX_ITERS):
        _w, _p, busy, _n = segment_estimate(cur, fam, rs, width, prefix, n_mb, moe, prefix0)
        hot = max((c for c in set(cur)), key=lambda c: busy[c])
        cands = []
        for l0 in range(L):
            for n in range(1, 5):
                l1 = l0 + n
                if l1 > L or any(cur[x] != cur[l0] for x in range(l0, l1)):
                    break
                src = cur[l0]
                if src in _BOOT_RANGES:      # pf2bspec-b2-1113: a boot-captured card keeps its range
                    continue
                targets = [c for c in allowed if c != src] if src == hot else \
                    [c for c in {cur[l0 - 1] if l0 > 0 else None, cur[l1] if l1 < L else None} if c and c != src]
                for t in targets:
                    if t in _BOOT_RANGES:
                        continue
                    if t in nq and any(fam[x] for x in range(l0, l1)):
                        continue
                    if not _ple_free(t, l0, l1):
                        continue
                    cands.append((l0, l1, t))
        improved = None
        for l0, l1, t in cands:
            trial = cur[:l0] + [t] * (l1 - l0) + cur[l1:]
            if src_empty := (cur[l0] not in trial):   # noqa: F841 -- never drop a card's last layer (five stages)
                continue
            if not fits(trial):
                continue
            w = segment_estimate(trial, fam, rs, width, prefix, n_mb, moe, prefix0)[0]
            if w < best * (1.0 - 1e-6) and (improved is None or w < improved[0]):
                improved = (w, trial)
        if improved is None:
            break
        best, cur = improved
    return cur


def segments_on() -> bool:
    return _flag(SEGMENTS_ENV)


def _refined(sp: "StagePlan", rows, prefix0: int, W: int, mbs, fam, rs, moe, wpre, wbudget, requests, reserve_mib, pm) -> Optional["StagePlan"]:
    """The multi-segment refinement of a contiguous plan, priced against it under the SAME diagonal estimate (wall = the contiguous flow-shop
    wall x estimate ratio). None when it does not beat the contiguous cut by ``SEG_MIN_GAIN`` or does not fit."""
    own: List[str] = []
    for st in sp.stages:
        own += [st.card] * st.layers
    n = len(mbs)
    e0 = segment_estimate(own, fam, rs, W, pm, n, moe, prefix0)[0]
    new = refine_segments(own, fam, rs, W, pm, n, moe, wpre, wbudget, list(dict.fromkeys(st.card for st in sp.stages)), prefix0)
    nq = _no_qsa_now()
    if any(c in nq and fam[l] for l, c in enumerate(new)):   # the plan-level check of the contiguous plan, here too (review B3)
        return None
    e1, pace, busy, nseg = segment_estimate(new, fam, rs, W, pm, n, moe, prefix0)
    if e1 > e0 * (1.0 - SEG_MIN_GAIN):
        return None
    segs = segments_of(new, fam)
    need, limit, swap, ok = vram(segs, W, prefix0 + sum(int(x) for x in rows), requests, fam, rs, len(set(new)), reserve_mib,
                                 episode_tokens=sum(int(x) for x in rows))
    # Decision 11.11.: like the priced plan above -- ``ok`` does not reject the refined cut; the refined plan carries its need (vram_ok rides on it).
    credit, credit_why = host_dense_credit(segs, fam)
    xw, lanes = transport_ms(segs, fam, swap, rs, credit)   # Ae4: the refined cut's own transports (the estimate ratio scales the rest of the wall)
    return dataclasses.replace(sp, stages=segs, wall_ms=(sp.wall_ms - sp.xfer_wall_ms) * e1 / e0 + xw, steady_ms=pace,
                               xfer_ms=lanes, xfer_wall_ms=xw, host_credit_mib=credit, credit_why=credit_why, traffic=traffic_parts(segs, W, rs, lanes),
                               bound=max(busy, key=lambda c: busy[c]), swap_mib=swap, need_mib=need, limit_mib=limit, vram_ok=ok,
                               busy_ms={c: busy[c] for c in dict.fromkeys(new)},
                               qsa_cost=qsa_cost(segs, W, prefix0, prefix0 + sum(int(x) for x in rows), sum(int(x) for x in rows), rs, requests))


def _fits_first(a: Any, b: Any) -> bool:
    """The selection order over priced plans (decision 11.11., same scheme as the follow ordering further down: ``(fits, speed)``): PASST
    FIRST -- every card's need within its limit -- THEN the faster wall. A plan that carries a room short only wins when NO fitting cut
    exists over the whole form; then the short rides on the plan and the booking decides it."""
    return (not a.vram_ok, a.wall_ms) < (not b.vram_ok, b.wall_ms)


def plan(rows: Sequence[int], prefix0: int = 0, *, order: Optional[Sequence[str]] = None, widths: Sequence[int] = WIDTHS,
         rs: Optional[Mapping[str, CardRates]] = None, layers: int = LAYERS, interval: int = FULL_ATTENTION_INTERVAL, requests: int = 1,
         reserve_mib: Optional[Mapping[str, float]] = None, min_gain: float = MIN_GAIN, require_all: Optional[bool] = None,
         top: int = TOP_ORDERS, cap_mib: Optional[Mapping[str, float]] = None, v100_qsa: Optional[bool] = None,
         offers: Optional[Mapping[str, "Offer"]] = None, dense_release: Optional[bool] = None, owner_follow: Optional[bool] = None,
         cards: Optional[Sequence[str]] = None, rope_stage: int = 1) -> StagePlan:
    """The best stage plan of an episode of passes ``rows`` starting at prefix ``prefix0``. ``rope_stage`` ((406)): the staged-YaRN stage of the episode's
    request(s) -- a stage >= 2 books the CUDA stage cards' RoPE reserve up to the stage's row offset + the prefix end and lets a V100 carry QSA up
    to stage-1 limit x stage (with ``V100_YARN_ENV``; off: no V100 QSA for such a request); the plan names it (``StagePlan.rope_stage``). ``cards`` (formhp-einecode FORCE): the SET of cards the chain may be built from for THIS call (must
    include the 5090; the planner still searches the order) -- ``FLLIPER_FORMHP_PF2B_STAGE_CARDS`` per call, used by the forced PF2b test episodes. ``order`` None = every order of the five cards is
    ranked by the DP's pace (``best_partition``: the busiest card's dense + owner share at the episode's mean prefix), the ``top`` orders are
    priced exactly with the flow shop over the real micro-batches (prefix grows per micro-batch; owners without a stage are flow-shop stages
    of their expert work), the VRAM of every stage card is checked (place swap, user reserve). PF2a = the same flow shop with every layer on
    the 5090. ``require_all`` (default: True when no order is given = the decision five stages) forces a range on every card.

    ``v100_qsa``: does the episode allow QSA on a V100? True = the caller KNOWS it is text-only; False = it has image / mRoPE positions; None
    (default) = the caller does not know -> no V100 QSA, named (P4: the planner is called with rows and prefix only, never the batch's
    mm_inputs; an image episode is planned like any other, only without V100 QSA, never refused). Which cards may carry QSA at all is the
    capability they REPORT (:func:`set_qsa_capable`), the staged-YaRN limit (:func:`set_rope_stage1_limit`) and the switch ``V100_QSA_ENV``; a card
    that may is priced (fp16 KV hold, KV_IN buffer, RoPE table, KV_OUT / KV_IN over the link), not excluded by its rate.

    pf2b5k-1110: ``offers`` = the Hauptverteiler's per-card offer (:class:`Offer`, ``formhp_pf2b_book.offers``; None / a card without one = the seed rows, named
    ``src=seed``); ``dense_release`` = does the executor release the 5090's dense copies per episode (None = its reported capability, today False: no credit).
    ``order`` None searches every ORDER over ALL cards of the form's pool -- one chain over the whole pool, every card of the pool holds a layer (decision
    11.11.), the best order is taken by the wall (``StagePlan.chains``). The pool is the cards that can take a stage here (``stage_pool``), never a fixed five.
    ``owner_follow``: may the plan have a V100 stage card hand its own experts of the other stages' layers to those stages' cards (:func:`_follow_variant`)? None =
    the executor's reported capability (today False: the best variant is only PRICED on the line, ``StagePlan.follow_price``); True chooses it when it is the best."""
    prev, prev_why, prev_cap = getattr(_CTX, "no_qsa", None), getattr(_CTX, "reasons", None), getattr(_CTX, "cap", None)
    prev_off, prev_dr = getattr(_CTX, "offers", None), getattr(_CTX, "dense_release", None)
    _CTX.offers, _CTX.dense_release = (dict(offers) if offers else None), dense_release
    # (474) the host card's room of THIS call: the household's reading where the call is a planning event of the running server (it carries offers), else
    # the boot plan's figure (the boot's nominal episode: the same in every rank process)
    prev_hr, _CTX.host_room = getattr(_CTX, "host_room", None), (_host_room_live() if offers else None)
    prev_of, _CTX.owner_follow = getattr(_CTX, "owner_follow", None), owner_follow
    prev_cards, _CTX.cards = getattr(_CTX, "cards", None), (tuple(str(c).lower() for c in cards) if cards else None)
    _CTX.cap = dict(cap_mib) if cap_mib else None
    _st = max(1, int(rope_stage or 1))
    prev_rs, _CTX.rope_stage = getattr(_CTX, "rope_stage", None), _st
    _end = max(0, int(prefix0)) + int(sum(int(x) for x in rows))
    # stage 1 = the call of before (two arguments: a replaced ``no_qsa_reasons`` of the old shape keeps working)
    reasons = no_qsa_reasons(_end, v100_qsa) if _st == 1 else no_qsa_reasons(_end, v100_qsa, _st)
    _CTX.no_qsa, _CTX.reasons = frozenset(reasons), reasons
    try:
        res = _plan(rows, prefix0, order=order, widths=widths, rs=rs, layers=layers, interval=interval, requests=requests,
                    reserve_mib=reserve_mib, min_gain=min_gain, require_all=require_all, top=top)
        return res if _st == 1 else dataclasses.replace(res, rope_stage=_st)
    finally:
        _CTX.rope_stage = prev_rs
        _CTX.no_qsa, _CTX.reasons, _CTX.cap = prev, prev_why, prev_cap
        _CTX.offers, _CTX.dense_release, _CTX.owner_follow = prev_off, prev_dr, prev_of
        _CTX.cards, _CTX.host_room = prev_cards, prev_hr


def _plan(rows: Sequence[int], prefix0: int = 0, *, order: Optional[Sequence[str]] = None, widths: Sequence[int] = WIDTHS,
          rs: Optional[Mapping[str, CardRates]] = None, layers: int = LAYERS, interval: int = FULL_ATTENTION_INTERVAL, requests: int = 1,
          reserve_mib: Optional[Mapping[str, float]] = None, min_gain: float = MIN_GAIN, require_all: Optional[bool] = None,
          top: int = TOP_ORDERS) -> StagePlan:
    _rs_in = rs or rates()
    unmeasured = frozenset(getattr(_rs_in, "unmeasured", frozenset()))   # V100 cards without a current free figure: expert owners (they stay in rs), never stage candidates
    rs = dict(_rs_in)
    _ex = pf2b_excluded()
    if _ex:     # end2-v3: a V100 taken out of PF2b after its 3rd ERROR gets no stage (the 5090 and the TP cards stay: exec refuses those by name)
        rs = {c: r for c, r in rs.items() if not (c in _ex and c in V100_CARDS)}
    reasons = {c: w for c, w in (getattr(_CTX, "reasons", None) or {}).items() if c in rs}
    no_qsa = frozenset(reasons)
    _say_no_qsa_once(reasons)
    fixed = tuple(order) if order else stage_order()
    if _ex and fixed:
        fixed = tuple(c for c in fixed if not (c in _ex and c in V100_CARDS))
    if fixed:   # formhp-v100vramask-1110: a V100 without a current free figure is no stage candidate (``rates().unmeasured``): the fixed order loses it (it stays an owner)
        fixed = tuple(c for c in fixed if c in rs and c not in unmeasured)
    fam = families(layers, interval)
    tokens = int(sum(int(x) for x in rows))
    prefix0 = max(0, int(prefix0))
    # pf2bplan-1110: the chain is built from the cards that CAN take a stage here (no stage service / a household cap below a one-layer stage / the
    # STAGE_CARDS set are left out, named in ``dropped``), never from a fixed five that one capped card turns into "no cut fits"
    # formhp-v100vramask-1110: a V100 without a current free figure (``unmeasured``) is an owner only, never a stage candidate -- left out of the pool
    rs_cand = {c: r for c, r in rs.items() if c not in unmeasured}
    if fixed:
        pool, dropped = [c for c in CARDS5 if c != HOST_CARD and c in rs_cand], {}
    else:
        # Decision 11.11. (PF2b = fester Schichtsplit ueber alle Karten der Form): ROOM is not a pool boundary. The offer (Ae2) and the
        # household's caps are NOT consulted here -- they stay what they are: the NEED the episode's booking asks the Hauptverteiler for
        # (vram's need/limit/swap, carried on the plan). A card leaves the pool only for a SERVICE reason: no stage service, no current
        # free figure (``unmeasured``), ``FLLIPER_FORMHP_PF2B_STAGE_CARDS``.
        pool, dropped = stage_pool(rs_cand, width=min(int(w) for w in widths), prefix_end=prefix0 + tokens, requests=requests,
                                   episode_tokens=tokens, fam=fam, cap_mib=None)
    pool = [c for c in pool if c not in unmeasured]   # vramask-1110: a card without a current free figure stays an expert owner (in rs) but is no stage candidate
    widths = _pinned_widths(widths, pool if not fixed else list(fixed))   # pf5d-1113: a boot-captured V100 stage runs at the width its graphs were recorded for
    # Decision 11.11.: the STANDARD planner plans over ALL X cards of the form -- one chain over the WHOLE pool (no subset chains that could win
    # by the wall clock and leave a card of the pool without a stage, the old Ae5 form). X is the size of the pool, never a fixed five. A card that is
    # not in the pool stays named-out the way it always was (no stage service / unmeasured / STAGE_CARDS, in ``dropped``); the VRAM check in ``vram``
    # stays the only fitting gate. Every pool card holds a layer (``require_all``); the best ORDER of the chain is taken by the wall. A fixed order is
    # its own single chain, as before.
    groups: List[Tuple[str, List[Tuple[str, ...]]]] = []
    if fixed:
        groups.append(("+".join(sorted(set(fixed), key=CARDS5.index)), [tuple(fixed)]))
    else:
        sub = list(pool)
        ords = [(HOST_CARD,) + p for p in itertools.permutations(sub)]
        ords = list(dict.fromkeys(ords + [tuple(o[i:] + o[:i]) for o in list(ords) for i in range(1, len(o))]))
        groups.append(("+".join(c for c in CARDS5 if c == HOST_CARD or c in sub), ords))
    orders = list(dict.fromkeys(o for _k, ords in groups for o in ords))
    chain_of = {o: k for k, ords in groups for o in ords}
    chains: Dict[str, float] = {k: 0.0 for k, _o in groups}   # chain -> best priced tok/s (0 = no cut fits)
    req_all = (not fixed) if require_all is None else bool(require_all)
    best: Optional[StagePlan] = None
    pf2a_best = math.inf
    to_refine: List[Tuple[float, int, Any, int, Any, Any, Any, Any, int]] = []
    fpool: List[Tuple[float, int, StagePlan, int, Any, int]] = []
    follow_best: Optional[Tuple[float, Tuple[str, ...], float, str, bool]] = None
    follow_ok = getattr(_CTX, "owner_follow", None)
    follow_ok = exec_owner_follow()[0] if follow_ok is None else bool(follow_ok)
    for W in widths:
        W = int(W)
        mbs = micro_batches(rows, W)
        if not mbs:
            continue
        pf2a_models = [_StageModel(rs[HOST_CARD], fam, 0, layers, True)] + [_OwnerModel(rs[c]) for c in OWNERS if c != HOST_CARD and c in rs]
        pf2a_best = min(pf2a_best, _makespan(mbs, prefix0, pf2a_models, IN_FLIGHT))
        pm = prefix0 + tokens // 2
        pre: Dict[str, List[float]] = {}
        for c in {c for o in orders for c in o}:
            acc, a = [0.0], 0.0
            for l in range(layers):
                a += rs[c].layer_ms(fam[l], W, pm) + (kv_wire_ms(rs[c], W, 1) if fam[l] else 0.0)   # + KV_OUT of a QSA layer (P1)
                acc.append(a)
            pre[c] = acc
        moe = {c: rs[c].moe_ms_per_row * W for c in rs}
        wbudget, wpre, _ = weight_budget(rs, W, prefix0 + tokens, requests, len(CARDS5), reserve_mib, episode_tokens=tokens)

        def _rank(bud: Dict[str, float]) -> List[Tuple[float, Tuple[str, ...], Tuple[int, ...]]]:   # the DP of this width, once per widening step
            rk: List[Tuple[float, Tuple[str, ...], Tuple[int, ...]]] = []
            ok_c: Dict[Tuple[str, int, int], bool] = {}     # one table of "may this card own [i, j)" for this ranking (this budget): shared by every order
            for o in orders:
                pace, cuts = best_partition(o, pre, fam, moe, layers, req_all, wpre, bud, ok_c)
                if math.isfinite(pace):
                    outside = [moe[c] for c in OWNERS if c not in o and c in rs]
                    rk.append((max([pace] + outside), o, cuts))
            rk.sort()
            return rk

        ranked = _rank(wbudget)
        if not ranked:
            # Decision 11.11. -- room is NEVER a plan refusal (kann es nie geben):
            # when no cut fits the priced weight budgets at all, ONLY the cards with a short get their budget raised -- and only to the least a
            # ONE-layer stage needs there (the old stage_pool computation: vram over a one-layer stage; the same figures vram later puts on the
            # plan), never to the whole range's need. The DP runs again over the same orders; the short rides on the plan (need_mib / limit_mib
            # from vram) and the episode's booking asks the Hauptverteiler for the room. SERVICE rules in _range_ok (no-QSA set, PLE) keep binding.
            least0: Dict[str, float] = {}
            for c0 in wbudget:                                       # per card: the LEAST a one-layer stage needs there (the old stage_pool computation)
                try:
                    n0, *_r = vram([Stage(c0, 0, 1, 0)], W, prefix0 + tokens, max(1, int(requests)), fam, rs, 2, reserve_mib, episode_tokens=tokens, cap_mib={})
                    least0[c0] = float(n0.get(c0, 0.0))
                except Exception:  # noqa: BLE001 -- no price for this card: keep its budget, the order still searched
                    least0[c0] = float(wbudget[c0])
            wbudget = {c: max(float(b), least0.get(c, float(b))) for c, b in wbudget.items()}
            ranked = _rank(wbudget)
        picked: List[Tuple[float, Tuple[str, ...], Tuple[int, ...]]] = []
        per_chain: Dict[str, int] = {}
        for item in ranked:   # the top ``top`` orders OF EACH CHAIN are priced exactly (one chain must not crowd out another)
            k_ = chain_of[item[1]]
            if per_chain.get(k_, 0) < max(1, int(top)):
                per_chain[k_] = per_chain.get(k_, 0) + 1
                picked.append(item)
        for _pace, o, cuts in picked:
            edges = (0,) + tuple(cuts) + (layers,)
            stages = [Stage(c, edges[i], edges[i + 1], sum(1 for l in range(edges[i], edges[i + 1]) if fam[l])) for i, c in enumerate(o)]
            live = [st for st in stages if st.layers > 0]
            if any(st.attn > 0 and st.card in no_qsa for st in live):   # the DP's rule, checked again where the plan is made
                continue
            owners_only = [_OwnerModel(rs[c]) for c in OWNERS if c not in [st.card for st in live] and c in rs]
            models = [_StageModel(rs[st.card], fam, st.l0, st.l1, k == 0) for k, st in enumerate(live)] + owners_only
            wall = _makespan(mbs, prefix0, models, IN_FLIGHT * len(live))
            wall += max([kv_in_ms(rs[c], na, prefix0) for c, na in _card_attn(live).items() if c in rs] + [0.0])   # KV_IN: the cards fill in parallel
            need, limit, swap, ok = vram(stages, W, prefix0 + tokens, requests, fam, rs, len(live), reserve_mib, episode_tokens=tokens)
            # Decision 11.11.: ``ok`` is NO rejection reason anymore. The cut stands with its VRAM figures; the short (need > limit on a card)
            # rides on the plan (need_mib / limit_mib / vram_ok) and the episode's booking asks the Hauptverteiler for the room there
            # (exec._book). A card of the form keeps its layer; nothing gets dropped because a card "does not fit".
            credit, credit_why = host_dense_credit(stages, fam)
            xw, lanes = transport_ms(stages, fam, swap, rs, credit)   # Ae4: per link, there and back, half hidden under the other stages
            xw = xw if len(live) > 1 else 0.0
            wall += xw
            steady = max(m.forward_ms(W, W, pm, False) for m in models)
            bound_m = max(models, key=lambda m: m.forward_ms(W, W, pm, False))
            busy = {m.name: m.forward_ms(W, W, pm, False) for m in models}
            sp = StagePlan(verdict="stages", reason="", width=W, micro_batches=len(mbs), stages=stages, steady_ms=steady, wall_ms=wall,
                           pf2a_ms=0.0, tokens=tokens, prefix0=prefix0, bound=bound_m.name, swap_mib=swap, need_mib=need, limit_mib=limit,
                           vram_ok=ok, src="".join(rs[c].src for c in o), busy_ms=busy, no_qsa=dict(reasons),
                           qsa_cost=qsa_cost(live, W, prefix0, prefix0 + tokens, tokens, rs, requests),
                           qsa_rate={c: rs[c].qsa_rate for c in sorted(V100_CARDS) if c in rs},
                           chain=chain_of[o], xfer_ms=lanes, xfer_wall_ms=xw, host_credit_mib=credit, credit_why=credit_why,
                           traffic=traffic_parts(stages, W, rs, lanes))
            if any(st.card in V100_CARDS for st in live):
                fpool.append((sp.wall_ms, len(fpool), sp, W, mbs, pm))
            if tokens > 0 and wall > 0:
                chains[chain_of[o]] = max(chains[chain_of[o]], tokens / wall * 1e3)
            if best is None or _fits_first(sp, best):
                best = sp
            if segments_on() and req_all and len(live) > 1:
                to_refine.append((sp.wall_ms, len(to_refine), sp, W, mbs, moe, wpre, wbudget, pm))
        # the segment search (a local search per plan) only on the REFINE_TOP best exact plans -- per order it cost seconds once every order
        # is priced exactly
        for _w, _i, sp, W_, mbs_, moe_, wpre_, wb_, pm_ in sorted(to_refine, key=lambda x: (x[0], x[1]))[:REFINE_TOP]:
            ref = _refined(sp, rows, prefix0, W_, mbs_, fam, rs, moe_, wpre_, wb_, requests, reserve_mib, pm_)
            if ref is not None and ref.wall_ms > 0:
                chains[sp.chain] = max(chains.get(sp.chain, 0.0), tokens / ref.wall_ms * 1e3)
            if ref is not None and ref.wall_ms > 0 and (best is None or _fits_first(ref, best)):
                best = ref                                                  # a refined cut replaces a fitting plan only when it fits too (or the old one already carried the short)
        to_refine = []
        # owner_follow: the best few V100 plans of this width, priced with a V100 stage card handing its own experts of the other stages'
        # layers to those stages' cards -- chosen only when ``follow_ok`` (the executor can do it / ``plan(owner_follow=True)``), else only the PRICE is kept
        for _w, _i, sp, W_, mbs_, pm_ in sorted(fpool, key=lambda x: (x[0], x[1]))[:FOLLOW_TOP]:
            vs = [c for c in dict.fromkeys(st.card for st in sp.stages if st.layers > 0) if c in V100_CARDS]
            for k_ in range(1, len(vs) + 1):
                for F in itertools.combinations(vs, k_):
                  for phi in FOLLOW_FRACS:
                    v = _follow_variant(sp, F, rows, prefix0, W_, mbs_, fam, rs, requests, reserve_mib, pm_, phi)
                    if v is None or v.wall_ms <= 0:
                        continue
                    tps = tokens / v.wall_ms * 1e3
                    if follow_ok and v.vram_ok:
                        chains[v.chain] = max(chains.get(v.chain, 0.0), tps)
                        if best is None or v.wall_ms < best.wall_ms:
                            best = v
                    elif follow_best is None or (v.vram_ok, tps) > (follow_best[4], follow_best[0]):   # the price: a variant that FITS first, then the faster
                        follow_best = (tps, tuple(v.follow), v.follow_phi, "fits" if v.vram_ok else f"VRAM short: {v.follow_short}", v.vram_ok)
        fpool = []
    chains_txt = {k: (f"{v:.0f}" if v > 0 else "-") for k, v in chains.items()}
    offer_txt = {c: _offer_text(_offer_for(c, rs[c])) for c in CARDS5 if c != HOST_CARD and c in rs}
    owner_src = {c: rs[c].owner_src for c in rs}
    if best is None:
        return StagePlan("pf2a", "vram / rules: no cut fits (swap ceiling, the 5090 room, no-QSA cards, PLE layers)", 0, 0, [], 0.0, pf2a_best,
                         pf2a_best, tokens, prefix0, "-", {}, {}, {}, False, "-", no_qsa=dict(reasons), dropped=dict(dropped),
                         chains=chains_txt, owner_src=owner_src, offer=offer_txt, credit_why=_dense_release_now()[1])
    best.pf2a_ms = pf2a_best
    best.dropped = dict(dropped)
    best.chains, best.owner_src, best.offer = chains_txt, owner_src, offer_txt
    best.follow_price = follow_best[:4] if (follow_best is not None and not best.follow) else None
    live = [st for st in best.stages if st.layers > 0]
    if len(live) <= 1:
        best.verdict, best.reason = "pf2a", "the best cut keeps every layer on the 5090"
    else:
        # formhp-pf2b-pf5b-1113: the verdict reads the gain calibrated by the boot's MEASURED stage episodes (formhp_pf2b_calib: R = (1+measured)/(1+planned) per episode, shrunk, clipped; 1.0
        # without a sample / with the switch off). StagePlan.gain / tok_s stay the raw price.
        try:
            from flliper.srt import formhp_pf2b_calib as _cal

            R, ncal = _cal.factor(), _cal.samples()
        except Exception:  # noqa: BLE001 -- the verdict never depends on the instrument
            R, ncal = 1.0, 0
        eff = (1.0 + best.gain) * R - 1.0
        best.calib = R
        cal = f" (x{R:.2f} from {ncal} measured stage episode(s): {100 * eff:+.1f} %)" if ncal and abs(R - 1.0) > 1e-9 else ""
        if eff < float(min_gain):
            best.verdict, best.reason = "pf2a", f"gain {100 * best.gain:+.1f} %{cal} below {100 * min_gain:.0f} %"
        else:
            best.reason = f"gain {100 * best.gain:+.1f} %{cal}"
    return best


#: Option 2 (PRICED, not built until the first stage boot measured):
#: during the episode hot experts move from the 5090 to the V100 (swap cascade), 60 / 40 to V100a / V100b, the V100 paying OPT2_COST_X per unit
OPT2_ENV = "FLLIPER_FORMHP_PF2B_OPT2_PRICE"
OPT2_FRACS = (0.15, 0.30, 0.45)
OPT2_COST_X = 2.5
#: (478) the shares in the rank order of the world's external cards (was a table by the names v100a / v100b): one card takes all, two 60 / 40, more share equally
OPT2_SHARES = (0.6, 0.4)


def opt2_split(cards: Optional[Sequence[str]] = None) -> Dict[str, float]:
    ext = [n for n, e in _WORLD if e] if cards is None else list(cards)
    if len(ext) == len(OPT2_SHARES):
        return dict(zip(ext, OPT2_SHARES))
    return {c: 1.0 / len(ext) for c in ext}


OPT2_SPLIT = opt2_split()


def option2_rates(rs: Mapping[str, CardRates], frac: float, cost_x: float = OPT2_COST_X) -> Dict[str, CardRates]:
    """The rates with ``frac`` of the 5090's owner work moved to the V100 (each moved unit costs ``cost_x`` there)."""
    out = dict(rs)
    moved = float(frac) * rs[HOST_CARD].moe_ms_per_row
    out[HOST_CARD] = dataclasses.replace(rs[HOST_CARD], moe_ms_per_row=rs[HOST_CARD].moe_ms_per_row - moved)
    for c, sh in OPT2_SPLIT.items():
        if c in out:
            out[c] = dataclasses.replace(out[c], moe_ms_per_row=out[c].moe_ms_per_row + sh * moved * cost_x)
    return out


def option2_price(rows: Sequence[int], prefix0: int, rs: Mapping[str, CardRates], *, order=None, requests: int = 1,
                  fracs: Sequence[float] = OPT2_FRACS, v100_qsa: Optional[bool] = None, widths: Sequence[int] = WIDTHS,
                  offers: Optional[Mapping[str, "Offer"]] = None) -> Tuple[float, float]:
    """(best moved fraction, its tok/s) -- a PRICE only; the expert move is not built."""
    best = (0.0, 0.0)
    for f in fracs:
        p = plan(rows, prefix0, order=order, rs=option2_rates(rs, f), requests=requests, v100_qsa=v100_qsa, widths=widths, offers=offers)   # the same freedom as the base plan
        t = p.tok_s if p.verdict == "stages" else p.pf2a_tok_s
        if t > best[1]:
            best = (float(f), float(t))
    return best


def opt2_on() -> bool:
    return _flag(OPT2_ENV)


def opt2_text(base_tok_s: float, opt2: Optional[Tuple[float, float]]) -> str:
    if opt2 is None:
        return ""
    f, t = opt2
    gain = (t / base_tok_s - 1.0) * 100.0 if base_tok_s > 0 else 0.0
    return f" opt2[moved={100 * f:.0f}% tok_s={t:.0f} ({gain:+.1f} %) priced, not built]"


def soll(tokens: int) -> float:
    for hi, s in SOLL:
        if int(tokens) < hi:
            return s
    return SOLL[-1][1]


def v100_qsa_text(p: StagePlan, gain: Optional[float] = None) -> str:
    """The V100-QSA effect of one plan, one fragment of the plan line: the QSA layers per V100 card, the cards kept free of QSA and why (correctness
    reasons only), which QSA measurement the V100 price stands on, and the priced cost items per card (fp16 KV hold, KV_IN buffer, RoPE table, select
    workspace in MiB; KV_OUT per micro-batch and KV_IN once, ms). ``gain`` = this plan's priced tok/s against the best plan without V100 QSA."""
    na = _card_attn(p.stages)
    lay = "/".join(str(na.get(c, 0)) for c in sorted(V100_CARDS))
    nq = ",".join(f"{c}:{w}" for c, w in sorted(p.no_qsa.items())) or "-"
    rate = "/".join(f"{c}:{r}" for c, r in sorted(p.qsa_rate.items())) or "-"
    cost = " ".join(
        f"{c}[" + " ".join(f"{k}={v:.1f}" for k, v in sorted(d.items())) + "]" for c, d in sorted(p.qsa_cost.items())) or "-"
    g = "" if gain is None else f" v100_qsa_gain={100.0 * gain:+.1f}%"
    return f"v100_qsa={lay} no_qsa={nq} qsa_rate={rate} qsa_cost_mib_ms={cost}{g}"


def pf2b5k_text(p: StagePlan) -> str:
    """pf2b5k-1110: what the plan stands on -- the chains checked with their priced tok/s and the chosen one (``subset=``), where each card's owner share came from
    (``owner_src=``: seed | live), the household offer read per card (``offer=free/ceiling/lend/src``), the transports per lane in ms (``xfer_ms=``, there and back,
    before the hidden half) and the 5090's dense credit (``host_dense_credit=MiB why=``; 0 = ``executor_copies``: the executor still copies)."""
    ch = " ".join(f"{k}:{v}" for k, v in p.chains.items()) or "-"
    osrc = "/".join(f"{c}:{v}" for c, v in sorted(p.owner_src.items())) or "-"
    off = " ".join(f"{c}={v}" for c, v in sorted(p.offer.items())) or "-"
    xf = " ".join(f"{c}={v:.0f}" for c, v in sorted(p.xfer_ms.items())) or "-"
    tr = " ".join(f"{c}[a={t[0]:.1f} b={t[1]:.0f} c={t[2]:.0f}]" for c, t in sorted(p.traffic.items())) or "-"
    fo = "-"
    if p.follow:
        fo = f"on:{','.join(p.follow)} share={p.follow_phi:.2f}"
    elif p.follow_price is not None:
        fp_ = p.follow_price
        fo = f"off priced[{','.join(fp_[1])} share={fp_[2]:.2f} tok_s={fp_[0]:.0f} {fp_[3]}: not chosen, the executor does not move experts to the stages yet]"
    return (f"subset={p.chain or '-'} chains_checked=[{ch}] owner_src={osrc} offer=[{off}] xfer_ms=[{xf}] xfer_wall_ms={p.xfer_wall_ms:.0f} "
            f"traffic_ms[a=boundary activations per micro-batch, b=owner/EP hidden states per micro-batch, c=weights per episode there+back]=[{tr}] owner_follow={fo} "
            f"host_dense_credit={p.host_credit_mib:.0f} why={p.credit_why or '-'}")


def plan_line(p: StagePlan, *, episode: int = 0, today_ms: float = 0.0, opt2: Optional[Tuple[float, float]] = None,
              v100_gain: Optional[float] = None) -> str:
    live = [s for s in p.stages if s.layers > 0]
    try:   # the stage runner's gate (formhp_pf2b_gate): active only when its selftest passed
        from flliper.srt import formhp_pf2b_gate as _g

        runner = _g.state().summary()
    except Exception:  # noqa: BLE001
        runner = "unknown"
    order = "/".join(s.card for s in p.stages) or "-"
    lay = "/".join(str(s.layers) for s in p.stages) or "-"
    att = "/".join(str(s.attn) for s in p.stages) or "-"
    rng = " ".join(f"{s.card}[{s.l0},{s.l1})" for s in live) or "-"
    vr = " ".join(f"{c}={p.need_mib.get(c, 0):.0f}/{p.limit_mib.get(c, 0):.0f}" for c in p.need_mib) or "-"
    sw = "/".join(f"{c}:{p.swap_mib.get(c, 0.0) / 1024:.2f}" for c in dict.fromkeys(s.card for s in p.stages) if c != HOST_CARD) or "-"
    nseg = sum(1 for s in p.stages if s.layers > 0)
    today = f"{p.tokens / today_ms * 1e3:.0f}" if today_ms > 0 else "?"
    bz = "/".join(f"{c}:{100.0 * v / p.steady_ms:.0f}" for c, v in p.busy_ms.items()) if p.steady_ms > 0 else "-"
    return (f"{MARK} episode={episode} tokens={p.tokens} prefix0={p.prefix0} verdict={p.verdict} reason=({p.reason}) width={p.width}x{p.micro_batches} "
            f"order={order} segments={nseg} layers={lay} attn={att} ranges={rng} steady_ms={p.steady_ms:.0f} wall_ms={p.wall_ms:.0f} tok_s={p.tok_s:.0f} "
            f"pf2a_ms={p.pf2a_ms:.0f} pf2a_tok_s={p.pf2a_tok_s:.0f} today_tok_s={today} soll={soll(p.tokens):.0f} bound={p.bound} busy_pct={bz} "
            f"swap_gib={sw} vram_mib[need/limit]={vr} src={p.src} calib={p.calib:.2f} runner={runner} {pf2b5k_text(p)} {v100_qsa_text(p, v100_gain)}{opt2_text(p.tok_s if p.verdict == 'stages' else p.pf2a_tok_s, opt2)} (a PRICE of the stage pipeline: every card owns one layer range "
            f"incl. its attention/GDN, micro-batches through the stages, tokens to the expert owners; steady = the busiest card per micro-batch; "
            f"pf2a = all dense on the 5090 with the partners overlapped; runner = the stage runner's gate (formhp_pf2b_gate): unless 'active' the "
            f"episode ran as today)")


# ---------------------------------------------------------------------------------------------------------------------------------------------
# episode hook (formhp_chunk_fit._longrest_end, scheduler thread: snapshot only; priced on a worker), ON line, FEATURE-EFFECT
# ---------------------------------------------------------------------------------------------------------------------------------------------

_STATE: Dict[str, Any] = {"said": False, "armed": False, "episodes": 0, "failed": 0, "lines": 0, "no_qsa_said": set()}
_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None
_POOL_LOCK = threading.Lock()


def _pool() -> concurrent.futures.ThreadPoolExecutor:
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="formhp-pf2b-stages")
        return _POOL


def on_line() -> str:
    return (f"{MARK} ON (S1a planner): every long-rest episode is priced as a stage pipeline -- every card owns one contiguous layer range incl. "
            f"its attention/GDN and their state, micro-batches of {'/'.join(str(w) for w in WIDTHS)} rows run through the stages ({IN_FLIGHT} in flight "
            f"per stage), tokens go to the expert owners; order {','.join(stage_order() or ('searched over the five cards',))}; five stages (one per card, "
            f"V100 in CUDA graphs, V100 QSA layers priced -- see the V100-QSA line); the cut balances each card's dense + owner expert work; the line names cut, width, pace, busy "
            f"share per card, VRAM per card (place swap) "
            f"and the PF2a price beside it; runner={'on' if runner_on() else 'off'} (not built: the episode runs as today); FEATURE-EFFECT "
            f"{EFFECT_NAME} books the priced tok/s against the Soll (< 12k: 5000, >= 12k: 9000); {ENV}=0 drops the line")


def v100_on_line() -> str:
    """Once per process: V100 QSA is ON and cost-based (default ON); which cards REPORT the capability (P3: no report = no QSA there)."""
    cap = ",".join(sorted(QSA_CAPABLE & V100_CARDS)) or "none reported"
    _rows = base_rows()
    rates_src = "/".join(f"{c}:{_rows[c].src}" for c in sorted(V100_CARDS))
    return (f"{MARK} V100-QSA ON cost-based (priced, not excluded by its rate) src={rates_src} capable_v100={cap} "
            f"rope_stage1={'none' if _ROPE_STAGE1 is None else _ROPE_STAGE1} switch={'on' if v100_qsa_switch() else 'off'} ({V100_QSA_ENV}); "
            f"costs: fp16 KV hold {V100_QSA_KV_BYTES} B/token/layer x max_reqs (pages per request, formhp_pf2b_compute_1cat.Pages), KV_IN buffer {V100_QSA_KVIN_BYTES} B/prefix token/layer, RoPE table {V100_ROPE_BYTES} "
            f"B/token per episode, select workspace {V100_SELECT_MIB:.0f} MiB, KV_OUT/KV_IN {KV_WIRE_BYTES} B/row/layer over the link of every non-5090 card; "
            f"excluded ONLY for correctness: not capable, request end > staged-YaRN stage-1, image/mRoPE or not-known-text-only episode")


def _verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    from flliper.srt import feature_effect as fe

    parts, bad = [], []
    for name, s in (("lt12k", 5000.0), ("ge12k", 9000.0)):
        v = f.samples.get("tok_s:" + name, [])
        if not v:
            continue
        p50 = fe.pct(v, 0.5)
        parts.append(f"{name}[n={len(v)} priced_tok_s_p50={fe.fmt(p50)} soll={s:.0f}]")
        if p50 < s:
            bad.append(f"{name} priced p50 {fe.fmt(p50)} tok/s (Soll {s:.0f})")
    vl = f.samples.get("v100_qsa_layers", [])
    vtxt = f" v100_qsa_layers[n={len(vl)} p50={fe.fmt(fe.pct(vl, 0.5))}]" if vl else ""
    extra = (" ".join(parts) or "-") + vtxt
    if bad:
        return "HARM", "; ".join(bad), extra + " (price; runner not built)"
    if not parts:
        return "idle", "idle: no long-rest episode was priced in this window", extra
    return "OK", "priced tok/s p50 at or above the Soll", extra + " (price; runner not built)"


def _arm() -> None:
    if _STATE["armed"]:
        return
    _STATE["armed"] = True
    try:
        from flliper.srt import feature_effect as fe

        fe.register(EFFECT_NAME, "priced_prefill_tok_s_stage_pipeline", 5000.0, None,
                    cost="a_flow_shop_price_per_long_rest_episode_(worker_thread)", lower_is_better=False,
                    physics_src=" (attnbench rates): 64k 10.3k tok/s at 32k prefix, 12.9k prefix-free",
                    verdict_fn=_verdict)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _effect(tokens: int, tok_s: float, v100_qsa_layers: Optional[int] = None, host_dense_credit: Optional[float] = None) -> None:
    try:
        from flliper.srt import feature_effect as fe

        _arm()
        fe.observe(EFFECT_NAME, float(tok_s), key="tok_s:" + ("lt12k" if int(tokens) < 12288 else "ge12k"))
        if v100_qsa_layers is not None:
            fe.observe(EFFECT_NAME, float(v100_qsa_layers), key="v100_qsa_layers")
        if host_dense_credit is not None:   # pf2b5k-1110 (Ae3): 0 = the executor still copies (why=executor_copies on the plan line)
            fe.observe(EFFECT_NAME, float(host_dense_credit), key="host_dense_credit")
    except Exception:  # noqa: BLE001
        pass


def note_episode(rows: Sequence[int], wall_ms: float, *, episode: int = 0, prefix0: int = 0, requests: int = 1,
                 v100_qsa: Optional[bool] = None) -> bool:
    """The long-rest episode ended (scheduler thread): copy the numbers, price + log on the worker. True when a line was queued. Never raises.
    ``v100_qsa`` as :func:`plan` (None = not known to be text-only -> no V100 QSA in the price)."""
    try:
        if not enabled():
            return False
        rows = [int(x) for x in rows if int(x) > 0]
        if not rows:
            return False
        _STATE["episodes"] += 1
        order = stage_order()   # None = searched

        def work() -> None:
            try:
                snap = rates()   # vramask-1110: on the worker, not the scheduler thread (the household reads behind it are O(1), nobody is asked)
                try:   # pf2b5k-1110 (Ae2): the same household offer the gate plans with, read on THIS worker thread (never the scheduler's)
                    from flliper.srt import formhp_pf2b_book as _pb

                    offs = _pb.offers() or None
                except Exception:  # noqa: BLE001 -- the seeds, named in the line
                    offs = None
                p = plan(rows, prefix0, order=order, rs=snap, requests=requests, v100_qsa=v100_qsa, offers=offs)
                n_v = sum(na for c, na in _card_attn(p.stages).items() if c in V100_CARDS) if p.verdict == "stages" else 0
                gain = None
                # the widths the price searches: the winner's width only (review B1: the comparison and the Option-2 prices were full searches over all
                # three widths -- ~2x the planning time on this worker thread; measured on the test box the gain is identical at the winner's width)
                wsel = (p.width,) if p.verdict == "stages" and p.width > 0 else WIDTHS
                if n_v > 0:   # the price of the freedom: the best plan WITHOUT V100 QSA beside this one (a price, not a measurement)
                    q = plan(rows, prefix0, order=order, rs=snap, requests=requests, v100_qsa=False, widths=wsel, offers=offs)
                    base = q.tok_s if q.verdict == "stages" else q.pf2a_tok_s
                    gain = (p.tok_s / base - 1.0) if base > 0 else None
                elif p.verdict == "stages":
                    gain = 0.0
                o2 = option2_price(rows, prefix0, snap, order=order, requests=requests, v100_qsa=v100_qsa, widths=wsel, offers=offs) if opt2_on() else None
                if not _STATE["said"]:
                    _STATE["said"] = True
                    logger.info("%s", on_line())
                    logger.info("%s", v100_on_line())
                try:   # the gate's selftest runs here, on this worker thread (never on the scheduler thread)
                    from flliper.srt import formhp_pf2b_gate as _g

                    _g.ensure_selftest(sync=True)
                except Exception:  # noqa: BLE001
                    pass
                logger.info("%s", plan_line(p, episode=episode, today_ms=float(wall_ms), opt2=o2, v100_gain=gain))
                _STATE["lines"] += 1
                _effect(p.tokens, p.tok_s if p.verdict == "stages" else p.pf2a_tok_s, n_v, p.host_credit_mib if p.verdict == "stages" else None)
            except Exception as exc:  # noqa: BLE001 -- an instrument
                _STATE["failed"] += 1
                logger.warning("%s price failed: %s: %s", MARK, type(exc).__name__, str(exc)[:200])

        _pool().submit(work)
        return True
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the give-back
        _STATE["failed"] += 1
        logger.warning("%s snapshot failed: %s: %s", MARK, type(exc).__name__, str(exc)[:200])
        return False
