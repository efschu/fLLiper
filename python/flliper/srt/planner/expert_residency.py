# SPDX-License-Identifier: Apache-2.0
"""The metal rules of expert residency, as ONE calculation for the planner.

fnFL2 H8, 23.09. The launcher's D-FRACTION-SOLVE named an edge of 0.807 for D-TP1
and 0.661 for D-TP2 -- both kill the boot (x98/x99: KV-pool
ValueError, 288 MiB too much, "before a single KV token"). Three terms were missing
from it, and all three are measured on the metal, not guessed:

1. THE BUFFER RULE. The GPU buffer per layer is NOT ``fraction x span +
   scratch``, but ``min(R + scratch, E)`` with ``R = ceil(fraction x E)``
   (``expert_offload.resident_slot_count``) and ``E`` = the LOCAL rows
   of the rank: the ``--rank-moe-ratio`` span (largest remainder over the
   checkpoint experts, ``distributed.utils.partition_units``) PLUS the
   pad row that the generic uneven expert cut creates at local index 0
   (``fused_moe_triton/layer.py``: ``num_local_experts = n_local +
   1``, FLLIPER_UNEVEN_MOE_EXPERT_SHARD=1). ``plan_load_time_staging`` builds
   ``buffer_slots = min(R + C, E)`` with ``C = min(scratch, E - R)``
   (``scratch_slot_count``). FLLIPER_MOE_POOL_STAGING is NOT a separate item:
   the staging rows lie INSIDE the scratch (``min(staging, C-1)``).
   Measured (fnFL2x97..x100, ``MoE expert-offload active on layer 47``):
   TP1 E=145 (144+1): 0.75 -> 109+36=145, 0.72 -> 105+40=145, 0.62 -> 90+48=138;
   TP2 E=177 (176+1): 0.54 -> 96+48=144, 0.52 -> 93+48=141; TP0 E=193: 0.006
   -> 2+70=72.

2. THE KV-POSTEN (KV item) AND THE ACTIVATION against the BUDGET (``--rank-gpu-memory-
   mib``), not against the card: the runtime computes ``rest = budget -
   'weights + runtime state' - mamba - speculative - activation`` and
   refuses at ``rest <= 0`` (``model_runner_kv_cache_mixin``), and the
   pool carries ``rest / cell`` tokens -- 262144 are mandatory.

3. THE FIXED RANG-POSTEN (per-rank item): ``'weights + runtime state'`` minus buffer bytes.
   It is MEASURED per rank on the metal (KV-budget-posts line or ValueError
   of the same boot) and carries gate/other/draft plus allocator gap. The
   draft share in it depends on FLLIPER_PDFLIP_DRAFT_SHARE_EMBED (H1b): with
   a shared vocabulary the draft's own BF16 embed_tokens/lm_head table
   drops out (2 x vocab x hidden x 2 B = 2425 MiB on the draft host).

4. (H33) THE CARD: the budget fits, the card does not. With capped KV
   (262144 tokens) budget is left over, and what fills the 5090 -- free
   blocks of private graph/tag pools (4993 MiB on D-TP0, unreachable for
   empty_cache) plus the transient of the heaviest forward -- is in
   no budget item. Section 4b computes the headroom against the near-
   OOM limit from measured points (``graph_pool_ledger``, W130).

5. (H50) THE TREE-ZUSTAND (tree state): items 3 and 4 are measurements of ONE tree. H39
   (FLLIPER_PDFLIP_DENSE_REPACK_OUTSIDE_POOL, d6b7d4a1d3) took 4354 MiB of
   dead checkpoint/repack blocks out of the tag pools on D-TP0 (fixed 11618 -> 7264 MiB,
   privat_frei 4993 -> 625 MiB, fnFL2x150 against x151/x158). The references
   therefore exist per state; the choice follows the switch of the D group,
   and the state of a log is the EFFECT ("checkpoint-format pool
   RELEASED"), never "the newest boot".

Everything here is pure (no torch), so that the launcher can compute it without a CUDA import;
the two mirrored runtime formulas (``resident_rows``,
``expert_span_by_rank``) are bound to their runtime sources by test.
"""

from __future__ import annotations

import math
import re
from typing import Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import msgspec

from flliper.srt.name_compat import tolerant_compile
from flliper.srt.planner import expert_layer_rows as _elr

MIB = float(1 << 20)
#: rc12e: rows of the persistent gather ring per expert tensor on every D rank
#: with an expert buffer -- the SAME number as
#: ``layers.moe.expert_offload.GATHER_RING_ROWS`` (a test binds them; the
#: launcher must not import the runtime module to read it).
GATHER_RING_ROWS = 16
GIB_IN_MIB = 1024.0

#: The W code of the refusal. W120 (H5, slot-swap buffer) and W121 (Flip-
#: peer leg) are assigned.
REFUSAL_CODE = "W122 PdFlipExpertResidencyOverBudget"

#: FLLIPER_PDFLIP_DRAFT_SHARE_EMBED is an EnvBool with default ON (H1b,
#: environ.py). The mirroring here is needed because the launcher the env of the
#: GROUP D reads, not its own.
DRAFT_SHARE_EMBED_ENV = "FLLIPER_PDFLIP_DRAFT_SHARE_EMBED"
DRAFT_SHARE_EMBED_DEFAULT = True

#: The runtime defaults of the two pool envs (``expert_offload``).
POOL_STAGING_ENV = "FLLIPER_MOE_POOL_STAGING"
POOL_STAGING_DEFAULT = 12

#: fnFL2 H50: FLLIPER_PDFLIP_DENSE_REPACK_OUTSIDE_POOL (H39, d6b7d4a1d3) is a
#: EnvBool with default ON (environ.py). It decides whether the checkpoint-
#: Tensors of the Dense-Marlin-Linears and the repack as dead blocks in the
#: tag pools sit (OFF: D-TP0 of the Next-Flash form 4354 MiB more 'weights +
#: runtime state', 4993 instead of 625 MiB privat_frei) or in its own load pool
#: and returned after loading (ON). The measured references
#: below therefore apply per state of this switch -- mirrored like
#: DRAFT_SHARE_EMBED, because the launcher reads the env of GROUP D.
DENSE_REPACK_OUTSIDE_POOL_ENV = "FLLIPER_PDFLIP_DENSE_REPACK_OUTSIDE_POOL"
DENSE_REPACK_OUTSIDE_POOL_DEFAULT = True

_TRUE = ("true", "1", "yes", "y")
_FALSE = ("false", "0", "no", "n")


# ---------------------------------------------------------------------------
# 1. die Pufferregel
# ---------------------------------------------------------------------------


def _same_footprint(model_path: str, reference_model: str) -> bool:
    """H87: is ``model_path`` the reference checkpoint in MEMORY FOOTPRINT (an
    abliterated derivative with identical config, shapes and formats counts)?"""
    from flliper.srt.pdflip import form as _form

    return _form.reference_model_verdict(str(model_path), str(reference_model))[0]


def resident_rows(local_experts: int, fraction: float) -> int:
    """``expert_offload.resident_slot_count``, char for char."""
    n = int(math.ceil(float(fraction) * int(local_experts)))
    return max(1, min(int(local_experts), n))


def buffer_rows(*, local_experts: int, fraction: float, scratch_rows: int) -> int:
    """GPU rows per layer that a rank really holds at ``fraction``.

    ``fraction >= 1`` or ``R >= E``: no offload, the full local stack
    (``plan_load_time_staging`` returns ``None``). Otherwise ``min(R + Scratch, E)``;
    fewer than two free rows is refused by the runtime
    (``scratch_slot_count``), and this computation refuses it exactly the same way.
    """
    E = int(local_experts)
    if float(fraction) >= 1.0:
        return E
    R = resident_rows(E, fraction)
    if R >= E:
        return E
    room = E - R
    if room < 2:
        raise ValueError(
            f"expert pool: {E} local rows with {R} resident leave {room} "
            f"Scratch row(s); the runtime requires at least 2 "
            f"(scratch_slot_count) -- fraction {fraction} is too high"
        )
    return min(R + min(int(scratch_rows), room), E)


def expert_span_by_rank(
    *, num_experts: int, ratios: Sequence[float]
) -> Tuple[int, ...]:
    """``distributed.utils._partition_units_raw``: Largest-Remainder, each
    rank >= 1, tie goes to the smaller rank. The sum is ``num_experts``;
    the ratios are a RATIO, not the row count."""
    n = len(ratios)
    units = int(num_experts)
    if units < n:
        raise ValueError(f"{units} experts are not enough for {n} ranks")
    total_w = float(sum(float(w) for w in ratios))
    if total_w <= 0.0:
        raise ValueError(f"--rank-moe-ratio {list(ratios)} has sum <= 0")
    quotas = [units * float(w) / total_w for w in ratios]
    sizes = [max(int(q), 1) for q in quotas]
    remaining = units - sum(sizes)
    for _ in range(max(0, -remaining)):
        i = max(range(n), key=lambda r: (sizes[r], -r))
        sizes[i] -= 1
    remaining = max(0, remaining)
    order = sorted(
        range(n), key=lambda r: (quotas[r] - int(quotas[r]), -r), reverse=True
    )
    for k in range(remaining):
        sizes[order[k % n]] += 1
    return tuple(sizes)


def largest_fraction_for_rows(
    *, local_experts: int, scratch_rows: int, max_rows: int
) -> Optional[float]:
    """The LARGEST fraction (3 digits, as it stands in argv) whose buffer
    fits in ``max_rows`` rows, or ``None`` if not even a
    resident expert plus scratch fits.

    Bounded above by ``R = E - 2``: that is the largest fraction that
    still builds an offload buffer (above that ``scratch_slot_count`` refuses;
    at ``fraction >= 1`` the runtime builds no pool and the slot swap
    has no buffer -- H5, W120).
    """
    E = int(local_experts)
    S = int(scratch_rows)
    M = int(max_rows)
    R = E - 2 if M >= E else min(M - S, E - 2)
    if R < 1:
        return None
    f = math.floor(R * 1000 / E) / 1000.0
    while f > 0.0 and resident_rows(E, f) > R:
        f = round(f - 0.001, 3)
    if f <= 0.0:
        return None
    return f


def d_rank_fraction_caps(
    owned: Sequence[int], pad_experts_per_rank: int = 1
) -> List[Optional[float]]:
    """AP2b 1006: the UPPER LIMIT of the planner proposal FR_D per D-rank -- the
    largest fraction at which the rank still builds its slot-swap buffer.

    A D-rank holds ``owned + pad`` local rows per layer (its experts
    from ``--rank-moe-ratio`` plus the zero-pad expert, #82 -- same
    count as ``expert_map.unbuilt_platztausch_buffers``). At FR_D 1.000
    (form A on 4 cards: each card holds its whole share) it builds
    NO buffer; the dry run refuses this as W120 and names per rank
    "largest fraction with buffer" -- that is exactly this number
    (:func:`largest_fraction_for_rows` with ``max_rows = E``: ``R = E - 2``,
    rounded down to 3 places, checked against ``resident_rows``). A planner
    that proposes more proposes a value that the launcher refuses.

    No reserve: the buffer is not a VRAM reservation, but the two
    scratch rows, without which the runtime does not build the slot swap
    (``scratch_slot_count``, ``MIN_SCRATCH_ROWS``). ``None`` for a rank
    with fewer than 3 local rows (it builds no buffer at any fraction --
    that is stated by the refusal, not the planner).

    ``owned`` is the ownership per rank with sum = expert count (form A
    ``FormAPlan.owned``); then it is element for element the span that
    ``expert_map.scaled_spans`` (``partition_units``) cuts from it."""
    pad = max(0, int(pad_experts_per_rank))
    out: List[Optional[float]] = []
    for o in owned:
        e = int(o) + pad
        out.append(largest_fraction_for_rows(local_experts=e, scratch_rows=0, max_rows=e)
                   if e > 0 else None)
    return out


def scratch_edge(
    *, local_experts: int, fraction: float, max_rows: int
) -> Tuple[int, Optional[int]]:
    """H50: the EDGE at GIVEN fraction -- ``(rows, scratch)``: how many
    buffer rows per layer can carry at most (``max_rows``, capped at E) and
    which FLLIPER_MOE_SCRATCH_SLOTS it yields (``rows - R``); ``None``,
    if fewer than the two scratch rows remain that the runtime requires
    (``scratch_slot_count``). No reserve: the limit is that of the balance."""
    E = int(local_experts)
    R = resident_rows(E, fraction) if float(fraction) < 1.0 else E
    rows = min(int(max_rows), E)
    s = rows - R
    return rows, (s if s >= 2 else None)


# ---------------------------------------------------------------------------
# 2. the draft with shared vocabulary
# ---------------------------------------------------------------------------


def draft_share_embed(env: Mapping[str, str]) -> bool:
    """FLLIPER_PDFLIP_DRAFT_SHARE_EMBED from the group env, EnvBool semantics."""
    raw = str(env.get(DRAFT_SHARE_EMBED_ENV, "")).strip().lower()
    if not raw:
        # UNIFY S3: the default follows the group's published form (profile
        # field draft.share_embed), exactly as the rank's EnvBool resolves it.
        from flliper.srt.pdflip.form import profile_switch_default

        return profile_switch_default(DRAFT_SHARE_EMBED_ENV, DRAFT_SHARE_EMBED_DEFAULT, env)
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    raise ValueError(f'{DRAFT_SHARE_EMBED_ENV}="{raw}" is not a Boolean')


def dense_repack_outside_pool(env: Mapping[str, str]) -> bool:
    """FLLIPER_PDFLIP_DENSE_REPACK_OUTSIDE_POOL from the group env, EnvBool semantics
    (H50: which tree state chooses the measured reference)."""
    raw = str(env.get(DENSE_REPACK_OUTSIDE_POOL_ENV, "")).strip().lower()
    if not raw:
        # UNIFY S2: the default follows the group's published form (profile),
        # exactly as the rank's EnvBool resolves it (pdflip/form.py).
        from flliper.srt.pdflip.form import profile_switch_default

        return profile_switch_default(
            DENSE_REPACK_OUTSIDE_POOL_ENV, DENSE_REPACK_OUTSIDE_POOL_DEFAULT, env)
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    raise ValueError(f'{DENSE_REPACK_OUTSIDE_POOL_ENV}="{raw}" is not a Boolean')


#: The row that a rank ONLY prints when H39 has taken effect on the metal: the
#: Checkpoint format pool existed and was returned after loading
#: (``pdflip_memory_saver._release_one_load_pool("ckpt")``; one still alive
#: block holds the pool and the row stays out). The state of a reference
#: is thus the measured EFFECT, not the switch.
_RX_H39_RELEASED = tolerant_compile(
    r"\[(?:[0-9-]+ [0-9:]+ )?TP\d+\] PDFLIP-TAG-POOL checkpoint-format pool RELEASED"
)


def boot_dense_repack_outside_pool(text: str) -> bool:
    """Does this D log have the H39 state (checkpoint format pool released)?"""
    return _RX_H39_RELEASED.search(text) is not None


def _boots_dense_repack_state(boots: Sequence[Tuple[str, str]]) -> bool:
    """The H39 state of ONE reference; mixing boots from both states would mean
    taking the maximum or minimum of two trees over 4,3 GiB on the 5090 --
    that is refused, not averaged."""
    states = {name: boot_dense_repack_outside_pool(text) for name, text in boots}
    if len(set(states.values())) > 1:
        raise ValueError(
            "Reference mixes trees before and after H39 (checkpoint-format pool "
            "RELEASED): %s" % states
        )
    return bool(next(iter(states.values()), False))


def draft_vocab_mib(
    *, vocab_size: int, hidden_size: int, dtype_bytes: int = 2
) -> float:
    """The OWN vocabulary tables of a NEXTN draft (embed_tokens +
    lm_head, BF16), which without H1b lie next to those of the target. Measured
    fnFL2x98..x100 ``pp0tp0-draft after load``: embed_tokens 1.18 + lm_head
    1.18 GiB = 2 x 248320 x 2560 x 2 B."""
    return 2.0 * int(vocab_size) * int(hidden_size) * int(dtype_bytes) / MIB


# ---------------------------------------------------------------------------
# 3. the measured fixed rank item
# ---------------------------------------------------------------------------


class DRankReference(msgspec.Struct, frozen=True, kw_only=True):
    """What a D boot booked to the budget per rank BESIDE the expert buffer,
    from its own log. Per term the maximum over the boots."""

    source: str
    #: Model directory name and --rank-tp-ratio of the reference boots: only for
    #: this form applies to ``fixed_mib``.
    model: str
    rank_tp_ratio: str
    #: 'weights + runtime state' minus buffer x layer x row, MiB.
    fixed_mib: Tuple[float, ...]
    mamba_mib: Tuple[float, ...]
    spec_mib: Tuple[float, ...]
    activation_mib: Tuple[float, ...]
    kv_cell_bytes: Tuple[int, ...]
    #: Rank whose draft carries experts (form A: the host); -1 = none.
    draft_host_rank: int
    #: Did the draft host hold its own embed_tokens/lm_head in the reference?
    draft_vocab_held: bool
    #: H50: the reference ran in the H39 state (dense repack outside the
    #: Tag pools, :func:`boot_dense_repack_outside_pool`)?
    dense_repack_outside_pool: bool = False
    #: H64: the verify form of the reference boots (``None`` = recurrent, otherwise
    #: the ring length L of the ReplaySSM spec ring), from the effect in the log.
    replayssm_spec_ring_len: Optional[int] = None
    #: H91b: the SEATS (--max-running-requests) of the reference boots. The
    #: Items 'mamba state pool' and 'speculative intermediate state' are
    #: seat-proportional; a boot with a different seat count rebooks them
    #: (:func:`seat_rebook`), instead of silently carrying the bs1 number forward.
    max_running: int = 1


_TP = r"\[(?:[0-9-]+ [0-9:]+ )?TP(\d+)\]"
_RX_BUFFER = re.compile(
    _TP + r" MoE expert-offload active on layer (\d+): \d+/\d+ experts resident "
    r"\+ \d+ scratch \(buffer=(\d+),"
)
_RX_POSTS = re.compile(
    _TP + r" \[world_rank \d+\] KV budget posts \(GiB\): weights \+ runtime "
    r"state=([0-9.]+), mamba state pool=([0-9.]+), speculative intermediate "
    r"state=([0-9.]+), prefill activation reserve=([0-9.]+)"
)
_RX_REFUSED = re.compile(
    r"KV cache under --rank-gpu-memory-mib on rank (\d+): .*? spent on weights "
    r"\+ runtime state ([0-9.]+) GiB; prefill activation reserve ([0-9.]+) GiB"
)
_RX_CELL = re.compile(_TP + r" KV pool sizing: available_bytes=\d+ .*?cell_size=(\d+),")
#: (card credit): the KV tokens for which the pool was built.
_RX_KV_TOKENS = re.compile(_TP + r" KV Cache is allocated\. .*?#tokens: (\d+)")
_RX_DRAFT = re.compile(
    _TP + r" \[vram-census\] pp0tp\d+-draft after load: model tensors on device "
    r"[0-9.]+ GiB = \{([^}]*)\}"
)


def _observe_boot(text: str, *, n_layers: int) -> Dict[str, Dict[int, float]]:
    obs: Dict[str, Dict[int, float]] = {
        k: {}
        for k in (
            "buffer",
            "wr",
            "mamba",
            "spec",
            "act",
            "cell",
            "draft_experts",
            "draft_vocab",
            "kv_tokens",
        )
    }
    layer_of: Dict[int, int] = {}
    for line in text.splitlines():
        m = _RX_BUFFER.search(line)
        if m:
            r, layer, buf = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if layer < n_layers and layer >= layer_of.get(r, -1):
                layer_of[r] = layer
                obs["buffer"][r] = float(buf)
            continue
        m = _RX_POSTS.search(line)
        if m:
            r = int(m.group(1))
            obs["wr"][r] = float(m.group(2)) * GIB_IN_MIB
            obs["mamba"][r] = float(m.group(3)) * GIB_IN_MIB
            obs["spec"][r] = float(m.group(4)) * GIB_IN_MIB
            obs["act"][r] = float(m.group(5)) * GIB_IN_MIB
            continue
        m = _RX_REFUSED.search(line)
        if m:
            r = int(m.group(1))
            obs["wr"][r] = float(m.group(2)) * GIB_IN_MIB
            obs["act"][r] = float(m.group(3)) * GIB_IN_MIB
            continue
        m = _RX_CELL.search(line)
        if m:
            obs["cell"][int(m.group(1))] = float(m.group(2))
            continue
        m = _RX_KV_TOKENS.search(line)
        if m:
            obs["kv_tokens"][int(m.group(1))] = float(m.group(2))
            continue
        m = _RX_DRAFT.search(line)
        if m:
            r, body = int(m.group(1)), m.group(2)
            obs["draft_experts"][r] = 1.0 if "experts" in body else 0.0
            obs["draft_vocab"][r] = (
                1.0 if ("embed_tokens" in body or "lm_head" in body) else 0.0
            )
    return obs


def d_rank_reference_from_logs(
    boots: Sequence[Tuple[str, str]],
    *,
    n_ranks: int,
    n_layers: int,
    slot_bytes: float,
    model: str,
    rank_tp_ratio: str,
    max_running: int = 1,
) -> DRankReference:
    """MEASURE the fixed rank item from D logs (``boots`` = (name, text)).

    Per boot and rank: ``fixed = 'weights + runtime state' - buffer x
    n_layers x slot`` -- both numbers from THE SAME log, otherwise no value. Across
    the boots, the maximum applies per term (the item scatters measured by up to
    130 MiB per rank: allocator gap of loading). If a rank is missing a term
    in ALL boots, it is refused, instead of inserting a zero.
    """
    layer_mib = float(n_layers) * float(slot_bytes) / MIB
    h39 = _boots_dense_repack_state(boots)
    ring = _boots_replayssm_spec_state(boots)
    fixed: Dict[int, float] = {}
    best: Dict[str, Dict[int, float]] = {
        k: {} for k in ("mamba", "spec", "act", "cell")
    }
    host = -1
    vocab_held = False
    for _name, text in boots:
        obs = _observe_boot(text, n_layers=n_layers)
        for r, wr in obs["wr"].items():
            if r in obs["buffer"]:
                fixed[r] = max(
                    fixed.get(r, float("-inf")), wr - obs["buffer"][r] * layer_mib
                )
        for key in best:
            for r, v in obs[key].items():
                best[key][r] = max(best[key].get(r, float("-inf")), v)
        for r, has in obs["draft_experts"].items():
            if has:
                host = r
                vocab_held = vocab_held or bool(obs["draft_vocab"].get(r, 0.0))
    missing = [
        f"{name} rang {r}"
        for name, table in (
            ("fixed(W+R & buffer)", fixed),
            ("activation", best["act"]),
            ("cell", best["cell"]),
        )
        for r in range(n_ranks)
        if r not in table
    ]
    if missing:
        raise ValueError(
            "D-reference incomplete in %s: %s"
            % ([b[0] for b in boots], ", ".join(missing))
        )
    return DRankReference(
        source=" + ".join(b[0] for b in boots),
        model=model,
        rank_tp_ratio=rank_tp_ratio,
        fixed_mib=tuple(round(fixed[r], 1) for r in range(n_ranks)),
        mamba_mib=tuple(round(best["mamba"].get(r, 0.0), 1) for r in range(n_ranks)),
        spec_mib=tuple(round(best["spec"].get(r, 0.0), 1) for r in range(n_ranks)),
        activation_mib=tuple(round(best["act"][r], 1) for r in range(n_ranks)),
        kv_cell_bytes=tuple(int(best["cell"][r]) for r in range(n_ranks)),
        draft_host_rank=host,
        draft_vocab_held=vocab_held,
        dense_repack_outside_pool=h39,
        replayssm_spec_ring_len=ring,
        max_running=max(1, int(max_running)),
    )


#: The measured reference of the Next-Flash-Form-A-D group (as of 5a96de48be).
#: Seats: both built-in NF references ran with --max-running-requests 1
#: (Form A, bs1). Evidence from its own numbers: 'mamba state pool' 393.2 MiB
#: = 7 slots x 56.17 MiB, and 7 = ceil(1 x (3 + 2) x 1.25) is exactly the
#: Slot formula of the runtime (``_auto_mamba_demand_size``, overlap on) for ONE
#: Seat; two seats would be 13 slots = 730 MiB. The spec item 224.3 MiB = 1
#: Seat x 4 draft rows x 56.07 MiB per request state confirms it.
#: Derived from :func:`d_rank_reference_from_logs` from the boots
#: fnFL2x98/x99/x100 ($FLLIPER_RIG_ROOT/evidence-665-f1/boot_weg2_fnFL2x{98,99,100}_*.D.log,
#: the same rows lie as a test fixture under
#: test/registered/unit/pdflip/fixtures/d_residency_h8/), the test
#: ``test_the_shipped_reference_is_the_logs_own_measurement`` binds it to
#: these logs. Refresh: ``--d-residency-reference-logs``.
D_RESIDENCY_REFERENCE_FNFL2 = DRankReference(
    source="fnFL2x98 + fnFL2x99 + fnFL2x100",
    model="Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist",
    rank_tp_ratio="1,0,0",
    fixed_mib=(13732.3, 954.1, 1035.2),
    mamba_mib=(393.2, 0.0, 0.0),
    spec_mib=(224.3, 0.0, 0.0),
    activation_mib=(1024.0, 1024.0, 1024.0),
    kv_cell_bytes=(14143, 768, 768),
    draft_host_rank=0,
    draft_vocab_held=True,
    dense_repack_outside_pool=False,
)

#: fnFL2 H50: the same measurement in the H39 state (tree from d6b7d4a1d3), of
#: :func:`d_rank_reference_from_logs` from fnFL2x151 (d6b7d4a1d3) and fnFL2x158
#: (c01951e3e1), both FR_D 0.06,0.51,0.48 / SCRATCH_D 82,48,48
#: ($FLLIPER_RIG_ROOT/evidence-665-f1/boot_weg2_fnFL2x1{51,58}_*.D.log, fixture under
#: test/registered/unit/pdflip/fixtures/d_h39_h50/). D-TP0: 'weights + runtime
#: state' 17.744 GiB (x150 before H39: 21.996) at 94 buffer rows -> fixed 7264
#: instead of 11618 MiB; the 4354 MiB are the same by which the weight tags in the
#: PDFLIP-DC-BREAKDOWN shrink (20720 -> 16366 MiB without weights_draft).
#: TP1/TP2 carry no Dense-Marlin-Linears, their item count equals x150.
D_RESIDENCY_REFERENCE_FNFL2_H39 = DRankReference(
    source="fnFL2x151 + fnFL2x158",
    model="Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist",
    rank_tp_ratio="1,0,0",
    fixed_mib=(7264.2, 1044.0, 921.9),
    mamba_mib=(393.2, 0.0, 0.0),
    spec_mib=(224.3, 0.0, 0.0),
    activation_mib=(1024.0, 1024.0, 1024.0),
    kv_cell_bytes=(14143, 768, 768),
    draft_host_rank=0,
    draft_vocab_held=False,
    dense_repack_outside_pool=True,
)


# ---------------------------------------------------------------------------
# 4. the edge per D rank
# ---------------------------------------------------------------------------


class DRankResidency(msgspec.Struct, frozen=True, kw_only=True):
    """A D-rank: each term of the budget balance, the run fraction and
    the largest that carries the budget with 262k KV."""

    rank: int
    budget_mib: float
    ratio: float
    span: int
    pad_rows: int
    local_experts: int
    scratch_rows: int
    staging_rows: int
    fraction: float
    resident_rows: int
    #: -1 = the runtime builds no buffer at all for this fraction (error
    #: in ``buffer_error``).
    buffer_rows: int
    buffer_error: str
    n_layers: int
    slot_mib: float
    expert_mib: float
    fixed_mib: float
    draft_vocab_delta_mib: float
    mamba_mib: float
    spec_mib: float
    activation_mib: float
    kv_tokens: int
    kv_cell_bytes: int
    kv_mib: float
    ceiling_fraction: Optional[float]
    ceiling_max_rows: int
    #: this rank's share of the token-cut full-attention KV; -1 = the
    #: cut is not modelled (every rank priced with its reference cell).
    kv_token_share: float = -1.0
    #: S3g floor (rc12z30b 28.09.): bytes per GLOBAL token of
    #: this rank's full-attention KV share under the cut (share x FA cell) --
    #: the only KV a Form A worker holds and trims; 0 = none (no cut, or a
    #: worker the cut gives no share).
    kv_stage_cell_bytes: int = 0

    @property
    def pre_kv_rest_mib(self) -> float:
        """``rest`` of the runtime BEFORE the KV pool; <= 0 is its ValueError."""
        return self.budget_mib - (
            self.expert_mib
            + self.fixed_mib
            + self.draft_vocab_delta_mib
            + self.mamba_mib
            + self.spec_mib
            + self.activation_mib
        )

    @property
    def kv_rest_mib(self) -> float:
        return self.pre_kv_rest_mib - self.kv_mib

    def kv_tokens_reachable(self, page_size: int = 64) -> int:
        if self.pre_kv_rest_mib <= 0.0 or self.kv_cell_bytes <= 0:
            return 0
        tokens = int(self.pre_kv_rest_mib * MIB) // int(self.kv_cell_bytes)
        return (tokens // int(page_size)) * int(page_size)

    @property
    def verdict(self) -> str:
        if self.buffer_rows < 0:
            return "RUNTIME VERWEIGERT DEN PUFFER"
        if self.pre_kv_rest_mib <= 0.0:
            return "STIRBT AM KV-POOL"
        if self.kv_rest_mib < 0.0:
            return "262K VERFEHLT"
        return "PASST"

    @property
    def refused(self) -> bool:
        return self.verdict != "PASST"


def reference_kv_cells_s0(reference: DRankReference) -> Tuple[int, ...]:
    """S0 (e56d78a4ab): the per-token KV cell a D rank of this boot
    builds, from a form A reference measured BEFORE S0.

    The shipped references (fnFL2x98-100, x151/x158) price a form A worker at
    768 B/token -- 12 layers x 64 B compressed QSA index keys. Since S0 a form
    A worker builds no QSA index (``qsa_index_on_rank = not
    this_rank_is_form_a_worker()``, :func:`kv_stage_trim_cell` names the same
    768 B as "no tensor on the card"): rc12z30w (0929_082743, TP1/TP2 'KV
    pool sizing: cell_size=12288', ONE pool of share x 262144 tokens) holds
    no key bytes on a worker. Booking them charged 262144 x 768 B = 192 MiB
    per 3080 that no allocation ever takes -- VRAM the expert rows were owed
    (freier-kv-platz-gehoert-experten). A worker's cell here is 0; the host
    cell stays the measurement. A reference that is not form A with ONE
    attention host is returned unchanged."""
    cells = tuple(int(c) for c in reference.kv_cell_bytes)
    try:
        tp = [int(x) for x in str(reference.rank_tp_ratio).split(",") if x.strip()]
    except ValueError:
        return cells
    hosts = [r for r, v in enumerate(tp) if v > 0]
    if len(tp) != len(cells) or len(hosts) != 1:
        return cells
    return tuple(c if r == hosts[0] else 0 for r, c in enumerate(cells))


def kv_token_cut_cells(
    reference: DRankReference,
    shares: Sequence[float],
    dcp_cell_bytes: int,
) -> Tuple[float, ...]:
    """the per-token KV cell of every D rank once the full-attention KV
    is cut by TOKENS over the ranks (uneven DCP under Form A).

    The reference is a Form A measurement: its attention host held the whole
    full-attention KV (``dcp_cell_bytes`` of its cell) plus the parts that stay
    on the host whatever the cut is (indexer, draft KV); a worker's cell is
    what it builds without attention. Cut by ``shares`` (a VECTOR OF RATIOS,
    normalised here -- rank-ratios-sind-verhaeltnis), rank r costs::

        (reference cell_r - dcp_cell if r held the full KV else cell_r)
            + share_r x dcp_cell

    with ``cell_r`` from :func:`reference_kv_cells_s0` (a worker's is 0 since S0).

    Refused, not guessed: a reference with more than one attention host (its
    cell already is a DCP slice), a share vector of the wrong length, a
    negative share or an all-zero one, and a cut larger than the host cell.
    """
    n = len(reference.kv_cell_bytes)
    if len(shares) != n:
        raise ValueError(
            "kv_token_cut_cells: %d D ranks, but %d KV token shares" % (n, len(shares))
        )
    if any(float(s) < 0.0 for s in shares) or sum(float(s) for s in shares) <= 0.0:
        raise ValueError("kv_token_cut_cells: shares %s are not a ratio vector" % (list(shares),))
    tp = [int(x) for x in str(reference.rank_tp_ratio).split(",") if x.strip()]
    hosts = [r for r, v in enumerate(tp) if v > 0]
    if len(tp) != n or len(hosts) != 1:
        raise ValueError(
            "kv_token_cut_cells: the reference %s (rank-tp-ratio %s) is not a Form A "
            "measurement with ONE attention host -- its cells cannot be re-cut"
            % (reference.source, reference.rank_tp_ratio)
        )
    host = hosts[0]
    if int(dcp_cell_bytes) <= 0 or int(dcp_cell_bytes) > int(reference.kv_cell_bytes[host]):
        raise ValueError(
            "kv_token_cut_cells: the token-cut cell %d B is not part of the host cell %d B"
            % (int(dcp_cell_bytes), int(reference.kv_cell_bytes[host]))
        )
    total = sum(float(s) for s in shares)
    s0 = reference_kv_cells_s0(reference)
    cells = []
    for r in range(n):
        fixed = float(s0[r]) - (float(dcp_cell_bytes) if r == host else 0.0)
        cells.append(fixed + float(shares[r]) / total * float(dcp_cell_bytes))
    return tuple(cells)


#: the resolution of the planner's token cut -- shares are whole
#: sixty-fourths (the page grid of the NF D group is 64 tokens, and a finer
#: vector would promise a split the owner stripes cannot realise).
KV_TOKEN_SHARE_GRID = 64
#: ``--d-kv-token-cut maxmin`` -- the planner solves the shares itself.
KV_TOKEN_CUT_MAXMIN = "maxmin"
#: S2b: ``--d-kv-token-cut joint`` -- the planner solves the shares AND
#: sets FR_D at every rank's edge (FR is set by the planner).
KV_TOKEN_CUT_JOINT = "joint"


def fa_kv_token_cell_bytes(text_cfg: Mapping[str, object], kv_dtype_bytes: int) -> int:
    """bytes per token of the FULL-ATTENTION KV -- the part of a Form A
    host cell the token cut moves (K+V of every full-attention layer).

    From the checkpoint, not a hand value: the full-attention layers of
    ``layer_types`` (else every ``full_attention_interval``-th layer), times
    K+V, times ``num_key_value_heads x head_dim``, times the KV dtype. NF:
    12 x 2 x 2 x 256 x 1 (fp8) = 12288, the 1.50 + 1.50 GB the rc12r TP0 log
    names for 262144 tokens. Refused when the geometry is not there.
    """
    kinds = list(text_cfg.get("layer_types") or ())
    if kinds:
        n_fa = sum(1 for k in kinds if k == "full_attention")
    else:
        interval = int(text_cfg.get("full_attention_interval") or 0)
        layers = int(text_cfg.get("num_hidden_layers") or 0)
        n_fa = layers // interval if interval > 0 else 0
    kv_heads = int(text_cfg.get("num_key_value_heads") or 0)
    head_dim = int(text_cfg.get("head_dim") or 0)
    if n_fa <= 0 or kv_heads <= 0 or head_dim <= 0 or int(kv_dtype_bytes) <= 0:
        raise ValueError(
            "fa_kv_token_cell_bytes: no full-attention KV geometry in the config "
            "(full-attention layers %d, kv heads %d, head_dim %d, dtype %d B)"
            % (n_fa, kv_heads, head_dim, int(kv_dtype_bytes))
        )
    return n_fa * 2 * kv_heads * head_dim * int(kv_dtype_bytes)


def _relative_ceiling(fit: "DRankResidency") -> float:
    return float(fit.ceiling_max_rows) / float(max(1, fit.buffer_rows))


def resident_edge_share(fit: "DRankResidency") -> float:
    """S2b: the share of this rank's local experts that stay RESIDENT at
    its edge -- ``min(ceiling rows - scratch, E - 2) / E`` (the same bound as
    :func:`largest_fraction_for_rows`; negative = not even the scratch fits).
    Independent of the driven fraction, non-increasing in the rank's KV share,
    and comparable between a 5090 and a 3080 (a card is judged by the part of
    ITS experts it holds, not by raw rows)."""
    E = int(fit.local_experts)
    rows = min(int(fit.ceiling_max_rows) - int(fit.scratch_rows), E - 2)
    return float(rows) / float(max(1, E))


def solve_kv_token_shares(
    solve: Callable[[Sequence[int]], Sequence["DRankResidency"]],
    n_ranks: int,
    grid: int = KV_TOKEN_SHARE_GRID,
    score: Optional[Callable[["DRankResidency"], float]] = None,
) -> Tuple[Tuple[int, ...], float]:
    """the token cut the planner chooses -- MAX-MIN of the relative row
    ceiling (ceiling / the buffer rows the rank's fraction asks for), in whole
    ``1/grid`` shares; the rules no-fixed-rank (no rank is the fixed
    one) and d-kv-totalpool (the shares cover the whole context once).

    ``solve(shares)`` is the D solve for one share vector. A rank's ceiling
    depends on its OWN share only (its KV is ``tokens x cell(share)``), so each
    rank is priced once per grid step (``k`` for the rank, ``grid - k`` parked
    on a neighbour, read back only for the rank itself). The shares are then
    handed out one sixty-fourth at a time to the rank that stays highest after
    taking it (ties: the lower rank). With every score non-increasing in its
    own share this reaches the max-min optimum -- a unit that would drop a rank
    below the optimum is only handed out when every rank already holds all it
    can at the optimum, and those hold at least ``grid`` -- and it spreads the
    slack instead of parking it on one card. Returns ``(shares, min score)``.

    ``score`` (S2b) replaces the relative ceiling, e.g. with
    :func:`resident_edge_share` when FR_D follows the cut.
    """
    value = score or _relative_ceiling
    n, g = int(n_ranks), int(grid)
    if n < 1 or g < 1:
        raise ValueError("solve_kv_token_shares: %d ranks, grid %d" % (n, g))
    score: List[List[float]] = []
    for r in range(n):
        row = []
        for k in range(g + 1):
            vec = [0] * n
            vec[r] = k
            if k < g:
                vec[(r + 1) % n] += g - k
            if n == 1:
                vec = [g]
            row.append(value(solve(vec)[r]))
        for k in range(g):
            if row[k + 1] > row[k] + 1e-9:
                raise ValueError(
                    "solve_kv_token_shares: rank %d ceiling rises with its KV share "
                    "(%d/%d -> %.3f, %d/%d -> %.3f) -- the solve is not monotone"
                    % (r, k, g, row[k], k + 1, g, row[k + 1])
                )
        score.append(row)

    take = [0] * n
    for _ in range(g):
        nxt = max(range(n), key=lambda r: (score[r][take[r] + 1], -r) if take[r] < g else (-1.0, -r))
        take[nxt] += 1
    return tuple(take), min(score[r][take[r]] for r in range(n))


def solve_joint_cut(
    solve: Callable[[Sequence[int]], Sequence["DRankResidency"]],
    fractions: Sequence[float],
    n_ranks: int,
    grid: int = KV_TOKEN_SHARE_GRID,
) -> Tuple[Tuple[int, ...], float, Tuple[float, ...], Tuple["DRankResidency", ...]]:
    """S2b: token cut AND FR_D in one solve.

    The ceiling of a rank does not depend on its fraction, so the cut is the
    max-min of :func:`resident_edge_share` over the shares, and FR_D is then
    every rank's edge (``ceiling_fraction``) at that cut -- FR follows the
    budget instead of being a stated start value (FR is set by the scheduler). A rank
    with no edge keeps its driven fraction; the W122 line then names it.
    Returns ``(cut, min resident share, FR_D, fits at the cut)``.
    """
    cut, low = solve_kv_token_shares(solve, n_ranks, grid, score=resident_edge_share)
    edge = tuple(solve(cut))
    fr = tuple(
        float(f.ceiling_fraction) if f.ceiling_fraction is not None
        else float(fractions[f.rank])
        for f in edge
    )
    return tuple(cut), low, fr, edge


#: S3f: ``--d-kv-token-cut owned`` -- the target form of the uneven-DCP
#: KV: the attention host holds NO full-attention KV (share 0;
#: QSA index, Mamba and draft stay on it), the workers carry it, and the MoE
#: OWNERSHIP vector (``--rank-moe-ratio``) is a free variable of the solve
#: next to the workers' shares and FR_D -- expert ownership moves to the host
#: card the KV frees. The ownership is the planner's, never a hand value.
KV_TOKEN_CUT_OWNED = "owned"
#: M1b: ``owned:<vector>`` -- the planner solves ownership
#: and FR_D as for ``owned``, the workers' shares are FORCED to the vector
#: (a measurement arm: the attention/LSE posts per share are what M1 records).
#: The x1 rule is then reported, not enforced -- the arm measures a form the
#: solve might not pick.
KV_TOKEN_CUT_OWNED_FORCED_PREFIX = "owned:"


def owned_cut_request(kv_token_shares) -> Tuple[bool, Optional[Tuple[float, ...]]]:
    """(is this an owned solve, the forced worker shares or None)."""
    if kv_token_shares == KV_TOKEN_CUT_OWNED:
        return True, None
    if isinstance(kv_token_shares, str) and kv_token_shares.startswith(
            KV_TOKEN_CUT_OWNED_FORCED_PREFIX):
        raw = kv_token_shares[len(KV_TOKEN_CUT_OWNED_FORCED_PREFIX):]
        try:
            vec = tuple(float(x) for x in raw.split(",") if x.strip())
        except ValueError:
            vec = ()
        if not vec or any(x < 0 for x in vec) or sum(vec) <= 0:
            raise ValueError("plan_d_residency: KV token cut %r: 'owned:' needs a share "
                             "vector of the D ranks" % kv_token_shares)
        return True, vec
    return False, None

#: S3f: cost of ONE expert row a decode round misses, per MoE layer, ms,
#: (attention host, worker). SEED, UNMEASURED: plan_s3_251 §1 from H29/x138
#: (5090 x16 ~0.1, 3080 x8 ~0.2). The M1 boot (S4a) writes the record that
#: replaces it (RECORD > BUILTIN > UNMEASURED, H94).
OWNED_MISS_MS_PER_ROW_SEED: Tuple[float, float] = (0.1, 0.2)
OWNED_MISS_MS_SOURCE_SEED = "Saat UNMEASURED (plan_s3_251 §1, H29/x138)"
#: S3f miss record (29.09., z30w: the round rule moved misses from the
#: 5090 to TP1 and the round got slower at bs1/bs2 -- the solve steered on
#: the seed). The measured cost of one missed row per MoE layer and card:
#:
#: * RECORD -- written by the D RANKS themselves at their sleep
#:   (``layers.moe.pool_miss_cost``, ``FLLIPER_PDFLIP_OWNED_MISS_RECORD=<dir>``):
#:   PR2 (30.09.): per timed prefill forward, its host-plan fetch device ms /
#:   the rows the SAME fetches loaded (``pairing`` = OWNED_MISS_PAIRING), counted
#:   only from OWNED_MISS_MIN_PAIRED_FORWARDS paired forwards per rank;
#: * LOG-BOOTSTRAP -- ``pdflip.tools.owned_miss_record`` from one D log, the
#:   TRANSITION ("from log (transition)") until the first rank record exists;
#:   it ranks under every rank record and is dropped once one is there;
#: * BUILTIN -- the profile constant ``OWNED_MISS_MS``;
#: * UNMEASURED -- the seed above (H94 rule, one tier more).
OWNED_MISS_KIND = "owned_miss_ms"
OWNED_MISS_RANK_KIND = "owned_miss_rank"
OWNED_MISS_RECORD = "RECORD"
OWNED_MISS_LOG_BOOTSTRAP = "LOG-BOOTSTRAP"
OWNED_MISS_BUILTIN = "BUILTIN"
OWNED_MISS_UNMEASURED = "UNMEASURED"
#: in the source text when the ranks' own records are there but cover too few forwards (the launcher looks for it)
OWNED_MISS_TOO_YOUNG = "RECORD too young"
OWNED_MISS_LOG_PROVENANCE = "aus Log (Uebergang)"
#: rank records within this span before the youngest one form one measurement
#: (a boot's phases); older ones belong to another form and are not mixed in
OWNED_MISS_RANK_WINDOW_S = 6 * 3600.0


def read_owned_miss_records(path: Optional[str]) -> List[Dict[str, object]]:
    """The log-bootstrap entries (``owned_miss_ms``) of the sidecar; a missing
    or broken sidecar is an ABSENCE (``[]``), never a zero."""
    if not path:
        return []
    import json

    try:
        with open(path) as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return []
    entries = data.get("samples") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return []
    return [e for e in entries if isinstance(e, dict) and e.get("kind") == OWNED_MISS_KIND]


def read_owned_miss_rank_records(directory) -> List[Dict[str, object]]:
    """The rank records the D ranks wrote (``pool_miss_cost.flush``); a missing
    directory or an unreadable file is skipped, never read as a zero.
    ``directory`` is one path or several (F0-F: the records root of the line and
    its pre-rename sibling, ``pool_miss_cost.record_dirs_for``); the records of
    all of them are one pool -- the youngest-window rule picks among them."""
    if not directory:
        return []
    import json
    import os

    dirs = [directory] if isinstance(directory, str) else [d for d in directory if d]
    out = []
    for d in dirs:
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        for name in names:
            if not (name.startswith("owned_miss_") and name.endswith(".json")):
                continue
            try:
                with open(os.path.join(d, name)) as fh:
                    rec = json.load(fh)
            except (OSError, ValueError):
                continue
            if isinstance(rec, dict) and rec.get("kind") == OWNED_MISS_RANK_KIND:
                out.append(rec)
    return out


def _owned_miss_pair(value: object) -> Optional[Tuple[float, float]]:
    try:
        pair = tuple(float(x) for x in value)  # type: ignore[union-attr]
    except (TypeError, ValueError):
        return None
    if len(pair) != 2 or not all(x > 0 for x in pair):
        return None
    return pair  # type: ignore[return-value]


def _owned_miss_model_ok(model: Optional[str], entry_model: object) -> bool:
    """H87: a record speaks for the checkpoint it was measured on, or for one
    with the same memory footprint (``pdflip.form.footprint_key``)."""
    if entry_model is None or model is None:
        return entry_model is None
    if str(entry_model).rstrip("/") == str(model).rstrip("/"):
        return True
    import os

    if os.path.basename(str(entry_model).rstrip("/")) == os.path.basename(str(model).rstrip("/")):
        return True
    try:
        from flliper.srt.pdflip import form as _form

        mine, _ = _form.footprint_key(str(model))
        theirs, _ = _form.footprint_key(str(entry_model))
    except Exception:  # noqa: BLE001 -- an unreadable checkpoint is no match
        return False
    return mine is not None and mine == theirs


#: PR (30.09.): a rank record counts only in the PAIRED form of
#: ``layers.moe.pool_miss_cost`` (PR2: one timed prefill forward's host-plan
#: fetch ms against the rows THE SAME fetches loaded) -- the older scopes mixed
#: graphed decode rows into the denominator (v1) or paired foreign halves (v2).
OWNED_MISS_PAIRING = "prefill_hostfetch_v3"
#: PR: RECORD beats the seed only from this many paired forwards on EVERY rank
#: of the youngest window; fewer stay the seed, and the line names the count.
OWNED_MISS_MIN_PAIRED_FORWARDS = 16


def _owned_miss_paired_window(records: Sequence[Mapping[str, object]], model: Optional[str]):
    mine = []
    for r in records:
        if r.get("kind") != OWNED_MISS_RANK_KIND or not _owned_miss_model_ok(model, r.get("model")):
            continue
        if r.get("pairing") != OWNED_MISS_PAIRING:
            continue
        try:
            t, rank = float(r["time_unix"]), int(r["rank"])
            fetch, rows, n = float(r["fetch_ms"]), int(r["miss_rows"]), int(r["rounds"])
        except (KeyError, TypeError, ValueError):
            continue
        if fetch > 0 and rows > 0 and n > 0:
            mine.append((t, rank, fetch, rows, n))
    if not mine:
        return []
    newest = max(t for t, *_ in mine)
    return [m for m in mine if m[0] >= newest - OWNED_MISS_RANK_WINDOW_S]


def owned_miss_paired_counts(records: Sequence[Mapping[str, object]], *,
                             model: Optional[str] = None) -> Dict[int, int]:
    """PR: paired forwards per rank in the youngest window (empty = none)."""
    out: Dict[int, int] = {}
    for _t, rank, _f, _r, n in _owned_miss_paired_window(records, model):
        out[rank] = out.get(rank, 0) + int(n)
    return out


def owned_miss_from_rank_records(
    records: Sequence[Mapping[str, object]], *, host: int, model: Optional[str] = None,
    min_forwards: int = OWNED_MISS_MIN_PAIRED_FORWARDS,
) -> Optional[Tuple[Tuple[float, float], str]]:
    """``((host ms, worker ms), source)`` from the ranks' own PAIRED records of
    this model -- the youngest window (``OWNED_MISS_RANK_WINDOW_S``), host =
    the attention host's rank, worker = the miss-weighted cost of the others
    -- or ``None`` when the window lacks the host or every worker, or when a
    rank of it has fewer than ``min_forwards`` paired forwards."""
    window = [m[:4] for m in _owned_miss_paired_window(records, model)]
    if not window:
        return None
    counts = owned_miss_paired_counts(records, model=model)
    if any(n < int(min_forwards) for n in counts.values()):
        return None
    hf = sum(f for _, r, f, _ in window if r == int(host))
    hr = sum(n for _, r, _, n in window if r == int(host))
    wf = sum(f for _, r, f, _ in window if r != int(host))
    wr = sum(n for _, r, _, n in window if r != int(host))
    if hr <= 0 or wr <= 0:
        return None
    return (hf / hr, wf / wr), "RECORD rank records (%d phase records, %d+%d rows)" % (
        len(window), hr, wr)


def resolve_owned_miss_ms(
    records: Sequence[Mapping[str, object]] = (),
    *,
    rank_records: Sequence[Mapping[str, object]] = (),
    host: int = 0,
    model: Optional[str] = None,
    builtin: Optional[Sequence[float]] = None,
    builtin_source: str = "",
) -> Tuple[Tuple[float, float], str, str]:
    """``(ms per missed row (host, worker), tier, source)`` for the owned
    solve: the ranks' own RECORD, else the LOG-BOOTSTRAP (youngest log entry
    of this model, named "aus Log (Uebergang)" -- ignored as soon as any rank
    record exists), else the BUILTIN profile constant, else the seed, named
    UNMEASURED. An entry without two positive costs is skipped, never read as
    a zero."""
    from_ranks = owned_miss_from_rank_records(rank_records, host=host, model=model)
    if from_ranks is not None:
        return from_ranks[0], OWNED_MISS_RECORD, from_ranks[1]
    counts = owned_miss_paired_counts(rank_records, model=model)
    young = ("; %s: paired forwards per rank %s < K=%d"
             % (OWNED_MISS_TOO_YOUNG, dict(sorted(counts.items())), OWNED_MISS_MIN_PAIRED_FORWARDS)) if counts else ""
    best: Optional[Tuple[str, Tuple[float, float], Mapping[str, object]]] = None
    for e in records:
        if e.get("kind", OWNED_MISS_KIND) != OWNED_MISS_KIND:
            continue
        pair = _owned_miss_pair(e.get("miss_ms_per_row"))
        if pair is None or not _owned_miss_model_ok(model, e.get("model")):
            continue
        at = str(e.get("at") or "")
        if best is None or at >= best[0]:
            best = (at, pair, e)
    if best is not None:
        e = best[2]
        return best[1], OWNED_MISS_LOG_BOOTSTRAP, "%s %s (%s, %s Runden)%s" % (
            OWNED_MISS_LOG_PROVENANCE, e.get("source") or e.get("boot_tag") or "?",
            best[0] or "?", e.get("rounds", "?"), young)
    pair = _owned_miss_pair(builtin) if builtin is not None else None
    if pair is not None:
        return pair, OWNED_MISS_BUILTIN, "BUILTIN %s%s" % (builtin_source or "OWNED_MISS_MS", young)
    return OWNED_MISS_MS_PER_ROW_SEED, OWNED_MISS_UNMEASURED, OWNED_MISS_MS_SOURCE_SEED + young
def owned_miss_per_rank_from_records(
    records: Sequence[Mapping[str, object]], *, n: int, model: Optional[str] = None,
    min_forwards: int = OWNED_MISS_MIN_PAIRED_FORWARDS,
) -> Optional[Tuple[Tuple[float, ...], str]]:
    """01.10. (owned cut from the profiles): ms per missed row for EVERY rank
    ``0..n-1`` from the ranks' own PAIRED records of the youngest window --
    each card at its own link (NF D: TP1 = NVML0 3080 x4 0.473, TP2 = NVML2
    3080 x8 0.217 ms/row, y6k records 01.10.; the (host, worker) pair pooled
    both 3080s into 0.314). ``None`` when a rank is missing or has fewer than
    ``min_forwards`` paired forwards -- then the pair stands."""
    window = [m[:4] for m in _owned_miss_paired_window(records, model)]
    if not window:
        return None
    counts = owned_miss_paired_counts(records, model=model)
    if any(int(counts.get(r, 0)) < int(min_forwards) for r in range(int(n))):
        return None
    out = []
    for r in range(int(n)):
        f = sum(x for _, rk, x, _ in window if rk == r)
        rows = sum(x for _, rk, _, x in window if rk == r)
        if rows <= 0 or f <= 0:
            return None
        out.append(f / rows)
    return tuple(out), "RECORD per rank (%d phase records, rows %s)" % (
        len(window), [sum(x for _, rk, _, x in window if rk == r) for r in range(int(n))])


#: 01.10. (owned cut from the profiles): the decode batch-size mix the owned
#: solve weights its round by -- the steady rounds of D-TP0 on y6k -dres
#: (01.10., agent load, dround.py): bs1 513, bs2 2143, bs3 2160
#: (bs4-6 = 638 rounds folded out: the seat count the gate holds is 1..3 most
#: of the hour). ``FLLIPER_PDFLIP_OWNED_BS_WEIGHTS`` = "1:w,2:w,..." replaces it,
#: "bs1" = the old bs1-only objective.
OWNED_BS_WEIGHTS_DEFAULT: Tuple[Tuple[int, float], ...] = ((1, 0.107), (2, 0.446), (3, 0.447))
OWNED_BS_WEIGHTS_SOURCE = "y6k -dres 01.10. 18:22-19:00Z, D-TP0 Runden bs1 513 / bs2 2143 / bs3 2160"
#: the batch sizes the x1 guard holds ("nothing slows bs1/bs2")
OWNED_X1_BS: Tuple[int, ...] = (1, 2)
OWNED_BASE_MODES = ("derive", "stated")


def owned_bs_weights() -> Tuple[Optional[Tuple[Tuple[int, float], ...]], str]:
    """``(weights, source)`` of the owned solve's batch-size mix; ``(None,
    ...)`` = the bs1-only objective. A malformed value is refused."""
    from flliper.srt.environ import envs

    raw = (envs.FLLIPER_PDFLIP_OWNED_BS_WEIGHTS.get() or "").strip()
    if not raw:
        return OWNED_BS_WEIGHTS_DEFAULT, OWNED_BS_WEIGHTS_SOURCE
    if raw.lower() == "bs1":
        return None, "FLLIPER_PDFLIP_OWNED_BS_WEIGHTS=bs1 (nur bs1, alter Solve)"
    out = []
    for part in raw.split(","):
        b, _, w = part.partition(":")
        try:
            bs, wt = int(b), float(w)
        except ValueError:
            raise ValueError("FLLIPER_PDFLIP_OWNED_BS_WEIGHTS=%r: '<bs>:<weight>,...'" % raw)
        if bs < 1 or wt < 0:
            raise ValueError("FLLIPER_PDFLIP_OWNED_BS_WEIGHTS=%r: bs >= 1, weight >= 0" % raw)
        out.append((bs, wt))
    tot = sum(w for _, w in out)
    if tot <= 0:
        raise ValueError("FLLIPER_PDFLIP_OWNED_BS_WEIGHTS=%r: weights sum to 0" % raw)
    return tuple((b, w / tot) for b, w in out), "FLLIPER_PDFLIP_OWNED_BS_WEIGHTS=%s" % raw


def owned_base_mode() -> str:
    """``derive`` (default): the planner derives the Form-A ownership itself;
    ``stated``: the --rank-moe-ratio given to the launcher is the Form-A base
    (the old hand base, an explicit override)."""
    from flliper.srt.environ import envs

    v = (envs.FLLIPER_PDFLIP_OWNED_BASE.get() or "derive").strip().lower()
    if v not in OWNED_BASE_MODES:
        raise ValueError("FLLIPER_PDFLIP_OWNED_BASE=%r: one of %s" % (v, "/".join(OWNED_BASE_MODES)))
    return v


#: S3f: the ATTENTION and LSE posts of T_r, named, SEED,
#: UNMEASURED -- without them the solve saw only expert misses and put the
#: whole FA-KV on one worker (desk probe 524k: cut 0/64/0). Per full-attention
#: layer and decode round, a rank that holds KV rows pays
#:   floor (kernel launch + latency, independent of its share)
#:   + query rows x share x cost of attending the whole sparse top-k,
#: and with a cut every rank pays the LSE merge collectives (A, T, Q, M of
#: F5, issued on all ranks). Seeds: per query row and FA layer over the full
#: top-k (indexer_budget 2048), 3080 ~0.0026 ms from H65 (QSA prefill 42 ms
#: per 16k chunk and layer), 5090 half; floor 0.02 ms; LSE 0.045 ms per FA
#: layer (plan_s3_251 §1: 30-60 us, H28 floor 12 us). M1 (DECODE-ROUND-COST
#: with the workers' attention share) writes the record that replaces them.
OWNED_ATTN_MS_PER_ROW_SEED: Tuple[float, float] = (0.0013, 0.0026)
OWNED_ATTN_FLOOR_MS_SEED = 0.02
OWNED_LSE_MS_PER_LAYER_SEED = 0.045
OWNED_ATTN_SOURCE_SEED = "Seed UNMEASURED (H65 QSA 3080, 5090 half; floor 0,02; LSE 0,045 ms/FA-Layer)"

#: S3f: the search grid -- ownership moves in steps of 8 ratio units
#: (a quarter of the smallest NF band), the workers' KV shares in 64ths
#: stepped by 4 (the page grid stays the runtime's).
OWNED_RATIO_STEP = 8
OWNED_SHARE_STEP = 4
#: S3f: the ranked estimates re-solved exactly (the memo's span may
#: round one expert differently than the full vector's)
OWNED_EXACT_CHECKS = 64
#: S3f round guard (29.09., finding z30n/z30r3 against z30k): the x1 rule
#: keeps every WORKER at or below its Form-A miss time and lets the HOST take
#: the rest -- on metal the host then became the rank the synchronized round
#: waits for (TP0 misses per seat +18..23 %, round bs1 +2.8..5.6 ms against
#: form A). ``workers`` (default) is the x1 rule as before; ``round`` reports
#: x1 but does not enforce it: feasible is every form with an edge on every
#: rank, ranked by the synchronized round (max T_r over ALL ranks, then the
#: next-worst rank -- :func:`owned_rank_key` -- then the sum, then the
#: ownership move).
#:
#: S54 (19.10.) ``sync`` (default): x1 is held where the user sees it -- the
#: SYNCHRONIZED round, max over ALL ranks, at every bs of the x1 set (and the
#: extend copy, max over all ranks, when the extend term is on) must not
#: exceed Form A's. ``workers`` held each worker to its own Form-A miss time,
#: so the KV cut's worker rows were always bought with host residency: on
#: rc14 (1019_010742) the published form ran TP0 at 68.42 ms bs1 against
#: 21.26 / 29.92 on the workers -- above Form A's 63.13 -- and TP0 bound every
#: D extend (16.1 ms copy per layer against 12.6 / 9.1). The 29.09. ``round``
#: metal loss (bs1 +4..9 ms, misses moved onto the x4 card) priced both 3080s
#: at one SEED cost; the solve now prices every card at its own measured cost
#: per row (01.10.) and ``sync`` refuses a predicted round above Form A's. A
#: form that misses x1 under ``sync`` is not refused but ranked behind every
#: form that keeps it (no planner gap stops a boot).
OWNED_X1_ENV = "FLLIPER_PDFLIP_OWNED_CUT_X1"
OWNED_X1_SCOPES = ("sync", "workers", "round")


def owned_x1_scope() -> str:
    """S3f: the x1 scope of the owned solve (``FLLIPER_PDFLIP_OWNED_CUT_X1``,
    default ``sync`` since S54); an unknown value is refused, never guessed."""
    import os

    v = (os.environ.get(OWNED_X1_ENV) or "sync").strip().lower()
    if v not in OWNED_X1_SCOPES:
        raise ValueError("%s=%r: one of %s" % (OWNED_X1_ENV, v, "/".join(OWNED_X1_SCOPES)))
    return v


class OwnedCut(msgspec.Struct, frozen=True, kw_only=True):
    """S3f: the planner's owned form, or why there is none."""

    ratios: Tuple[int, ...]
    cut: Tuple[int, ...]
    fractions: Tuple[float, ...]
    fits: Tuple["DRankResidency", ...]
    #: the bs1 miss time per rank of the chosen form and of Form A (no cut,
    #: stated ownership), ms per round.
    round_ms: Tuple[float, ...]
    base_ratios: Tuple[int, ...]
    base_round_ms: Tuple[float, ...]
    candidates: int
    feasible: int
    #: M1b: the shares were forced (``owned:<vector>``); ``x1_ok`` says
    #: whether the forced form keeps the x1 rule (reported, not enforced).
    forced: bool = False
    x1_ok: bool = True
    #: budget solves the search ran (the per-rank memo) and its wall time, s
    solves: int = 0
    elapsed_s: float = 0.0
    #: 01.10.: T_r per decode batch size of the chosen form and of Form A
    #: (``((bs, (T_0, T_1, ...)), ...)``), the bs mix it was weighted by and
    #: the weighted round (sum over bs of weight x max_r T_r), ms
    round_ms_by_bs: Tuple[Tuple[int, Tuple[float, ...]], ...] = ()
    base_round_ms_by_bs: Tuple[Tuple[int, Tuple[float, ...]], ...] = ()
    bs_weights: Tuple[Tuple[int, float], ...] = ()
    objective_ms: float = 0.0
    base_objective_ms: float = 0.0
    #: 01.10. (y6n): candidates the hard limits refused (pool
    #: step, wave floor at the wave cap, top KV stage -- :func:`owned_wave_floor`),
    #: the limits they were held to, and whether the solve kept the base
    #: ownership because the best other one gained less than ``switch_gain``
    guard_refused: int = 0
    guard: Tuple[Tuple[str, object], ...] = ()
    stayed: bool = False
    best_other_objective_ms: float = 0.0
    #: scratch rows per rank the chosen form needs on top of the given ones
    #: for the wave floor (:func:`owned_scratch_raise`); empty = none
    scratch_raise: Tuple[int, ...] = ()
    #: S54 (19.10.): the expert copy of one D extend per rank and MoE layer
    #: summed over the layers (:func:`owned_extend_ms`, ms) of the chosen form
    #: and of Form A, and the extends per decode round it was weighted by;
    #: empty / 0.0 = the extend term is off (no link of every rank)
    extend_ms: Tuple[float, ...] = ()
    base_extend_ms: Tuple[float, ...] = ()
    extend_per_round: float = 0.0


def owned_miss_rows(fit: "DRankResidency", *, num_experts: int, ids_per_step: int) -> float:
    """S3f: expected expert rows a round misses on this rank, per MoE
    layer -- the rows it cannot hold at its edge (``E - min(ceiling, E)``)
    times the chance that a uniformly routed step touches a given expert,
    ``1 - (1 - 1/N)^ids``. Uniform routing is named, not measured (the #45
    oracle dump would sharpen it)."""
    E = int(fit.local_experts)
    held = min(int(fit.ceiling_max_rows), E)
    p = 1.0 - (1.0 - 1.0 / float(max(1, num_experts))) ** int(max(1, ids_per_step))
    return float(max(0, E - held)) * p


#: heat record kind (``layers.moe.pool_heat.RECORD_KIND``), read here
#: without importing the layer module
OWNED_HEAT_KIND = "moe_heat"


def owned_heat_from_records(
    records: Sequence[Mapping[str, object]], *, num_experts: int,
) -> Optional[Tuple[Tuple[float, ...], str]]:
    """01.10. (owned cut from the profiles): the routed-lane share of every
    GLOBAL expert from the heat records of this checkpoint (one record
    per D rank and phase, local ids mapped by the layer's ``global_lo``; the
    pad row is not an expert). Shares sum to 1 over the experts; ``None``
    without a record that counted a lane -- then the solve stays uniform
    (named in its line)."""
    lanes = [0] * int(num_experts)
    recs = 0
    for r in records:
        if r.get("kind") != OWNED_HEAT_KIND:
            continue
        used = False
        for layer in r.get("layers") or ():
            lo = layer.get("global_lo")
            counts = layer.get("counts") or ()
            if lo is None:
                continue
            n = len(counts) - (1 if layer.get("pad") else 0)
            for i in range(max(0, n)):
                g = int(lo) + i
                if 0 <= g < len(lanes) and int(counts[i]) > 0:
                    lanes[g] += int(counts[i])
                    used = True
        recs += int(used)
    tot = float(sum(lanes))
    if tot <= 0:
        return None
    return (tuple(x / tot for x in lanes),
            "HITZE-RECORD (%d Records, %d Lanes)" % (recs, int(tot)))


def owned_miss_rows_heat(fit: "DRankResidency", *, span: Tuple[int, int],
                         heat: Sequence[float], ids_per_step: int) -> float:
    """01.10.: :func:`owned_miss_rows` with the measured heat instead of
    uniform routing -- the rank holds its ``min(ceiling, E)`` hottest experts
    of its global span ``[lo, hi)``, every colder one is missed with
    ``1 - (1 - s_e)^ids`` (``s_e`` = its share of the routed lanes)."""
    lo, hi = int(span[0]), int(span[1])
    held = min(int(fit.ceiling_max_rows), int(fit.local_experts))
    cold = sorted((float(heat[g]) for g in range(lo, min(hi, len(heat)))), reverse=True)[held:]
    ids = int(max(1, ids_per_step))
    return float(sum(1.0 - (1.0 - min(1.0, s_e)) ** ids for s_e in cold))


def owned_spans(ratios: Sequence[int], num_experts: int) -> Tuple[Tuple[int, int], ...]:
    """The contiguous global span of every rank for an ownership vector (the
    largest-remainder split the runtime uses, rank order)."""
    sizes = expert_span_by_rank(num_experts=int(num_experts), ratios=list(ratios))
    out, lo = [], 0
    for sz in sizes:
        out.append((lo, lo + int(sz)))
        lo += int(sz)
    return tuple(out)


def owned_round_ms(fits: Sequence["DRankResidency"], *, host: int, num_experts: int,
                   ids_per_step: int, n_layers: int,
                   miss_ms: Tuple[float, float] = OWNED_MISS_MS_PER_ROW_SEED,
                   shares: Optional[Sequence[int]] = None, fa_layers: int = 0,
                   rows_per_round: int = 1, merged: bool = False,
                   attn_ms: Tuple[float, float] = OWNED_ATTN_MS_PER_ROW_SEED,
                   attn_floor_ms: float = OWNED_ATTN_FLOOR_MS_SEED,
                   lse_ms: float = OWNED_LSE_MS_PER_LAYER_SEED,
                   miss_ms_rank: Optional[Sequence[float]] = None,
                   heat: Optional[Sequence[float]] = None,
                   spans: Optional[Sequence[Tuple[int, int]]] = None) -> Tuple[float, ...]:
    """S3f: T_r = missed rows x MoE layers x cost per row of the card,
    plus (``fa_layers`` > 0) the attention post of the rank's KV share
    ``shares`` (floor + rows x share x cost per row, only where the share is
    > 0) and, when ``merged`` (a token cut), the LSE merge on every rank.
    ``miss_ms_rank`` (01.10.) prices each rank at its own card's cost per
    missed row instead of the (host, worker) pair; ``heat`` + ``spans``
    price the missed rows from the measured heat (:func:`owned_miss_rows_heat`)."""
    total = float(sum(shares)) if shares else 0.0
    out = []
    for f in fits:
        own = f.rank == host
        cost = (float(miss_ms_rank[f.rank]) if miss_ms_rank is not None
                else float(miss_ms[0] if own else miss_ms[1]))
        rows = (owned_miss_rows_heat(f, span=spans[f.rank], heat=heat, ids_per_step=ids_per_step)
                if heat is not None and spans is not None
                else owned_miss_rows(f, num_experts=num_experts, ids_per_step=ids_per_step))
        t = rows * int(n_layers) * cost
        if int(fa_layers) > 0 and total > 0:
            share = float(shares[f.rank]) / total
            if share > 0:
                t += int(fa_layers) * (float(attn_floor_ms) + int(rows_per_round) * share
                                       * float(attn_ms[0] if own else attn_ms[1]))
            if merged:
                t += int(fa_layers) * float(lse_ms)
        out.append(t)
    return tuple(out)


#: S54 (19.10.): the D extend the owned solve prices besides the decode
#: round. SEED from rc14 (boot ...dauer10190107_92dd662831_1019_010742.D.log,
#: TP0, log-order gaps between decode rounds): 476 D extends
#: against 18573 decode rounds (0.0256 extends per round), median 64-255 new
#: tokens per single extend (168 of 356 single-extend gaps). At T >= ~150 a
#: forward touches every expert of a rank (1 - (1 - 1/512)^(T*10) >= 0.95),
#: so the copy is ~ the rank's non-held experts x its link. Measured there
#: (H107 EAGER-LRU layer 0, 33 host-plan extends): misses per layer TP0 91.5 /
#: TP1 32.1 / TP2 48.1 -> 16.1 / 12.6 / 9.1 ms per layer at the card probe's
#: pinned H2D (14.42 / 6.47 / 13.40 GB/s): TP0 is the clock of every extend.
OWNED_EXTEND_TOKENS_SEED = 256
OWNED_EXTEND_PER_ROUND_SEED = 0.0256
OWNED_EXTEND_SOURCE_SEED = ("Saat rc14 1019_010742 05:25-06:15Z: 476 D-Extends / 18573 Decode-"
                            "Rounds, median 64-255 new tokens per extend")


def owned_extend_form() -> Tuple[int, float, str]:
    """S54: ``(tokens per extend, extends per decode round, source)`` of the
    owned solve's extend term. ``FLLIPER_PDFLIP_OWNED_EXTEND_TOKENS`` /
    ``FLLIPER_PDFLIP_OWNED_EXTEND_PER_ROUND`` replace the rc14 seed; a
    malformed or negative value is refused, never guessed."""
    from flliper.srt.environ import envs

    raw_t = (envs.FLLIPER_PDFLIP_OWNED_EXTEND_TOKENS.get() or "").strip()
    raw_r = (envs.FLLIPER_PDFLIP_OWNED_EXTEND_PER_ROUND.get() or "").strip()
    try:
        tok = int(raw_t) if raw_t else OWNED_EXTEND_TOKENS_SEED
        rate = float(raw_r) if raw_r else OWNED_EXTEND_PER_ROUND_SEED
    except ValueError:
        raise ValueError("FLLIPER_PDFLIP_OWNED_EXTEND_TOKENS=%r / _PER_ROUND=%r: int / float"
                         % (raw_t, raw_r))
    if tok < 1 or rate < 0:
        raise ValueError("FLLIPER_PDFLIP_OWNED_EXTEND_TOKENS=%r >= 1, _PER_ROUND=%r >= 0"
                         % (raw_t, raw_r))
    src = (OWNED_EXTEND_SOURCE_SEED if not (raw_t or raw_r) else
           "FLLIPER_PDFLIP_OWNED_EXTEND_TOKENS=%s _PER_ROUND=%s" % (raw_t or "-", raw_r or "-"))
    return tok, rate, src


def owned_extend_row_ms(h2d_gbps: Sequence[Optional[float]], row_bytes: int
                        ) -> Optional[Tuple[float, ...]]:
    """S54: ms to copy one expert row of ONE MoE layer (``row_bytes``) over
    each rank's host link at its measured pinned H2D rate (GB/s, the card
    probe -- the copy-engine number; the UVA gather runs at ~94 % of it,
    S51). ``None`` when any rank has no measured rate: the extend term is
    then off and named, never priced from a nameplate."""
    out = []
    for g in h2d_gbps:
        if g is None or float(g) <= 0.0 or int(row_bytes) <= 0:
            return None
        out.append(float(row_bytes) / (float(g) * 1e9) * 1e3)
    return tuple(out)


def owned_miss_rank_from_link(miss_ms: Tuple[float, float], row_ms: Sequence[float], host: int
                              ) -> Tuple[float, ...]:
    """S54: per-card decode miss cost when no rank record exists -- the
    (host, worker) pair split over the cards by their measured link, so the
    x4 3080 is never priced like the x8 one (the 29.09. ``round`` loss: one
    pooled worker SEED moved the misses onto the x4 card). The host keeps
    its own cost; every worker gets the worker cost x its link time over the
    workers' mean link time (the mean stays the pooled value)."""
    workers = [r for r in range(len(row_ms)) if r != host]
    mean_w = sum(float(row_ms[r]) for r in workers) / max(1, len(workers))
    return tuple(float(miss_ms[0]) if r == host else
                 float(miss_ms[1]) * float(row_ms[r]) / mean_w for r in range(len(row_ms)))


def owned_extend_ms(fits: Sequence["DRankResidency"], *, num_experts: int, n_layers: int,
                    extend_ids: int, row_ms: Sequence[float],
                    heat: Optional[Sequence[float]] = None,
                    spans: Optional[Sequence[Tuple[int, int]]] = None) -> Tuple[float, ...]:
    """S54: the expert copy of one D extend per rank, ms: the rows the
    extend's ``extend_ids`` routed pairs miss on the rank (the same miss
    model as the decode round, :func:`owned_miss_rows` / the heat variant,
    with the extend's ids) x MoE layers x the rank's link cost per row.
    The ranks wait on each other at every layer's all-reduce, so the extend
    lasts max_r of this (plus compute)."""
    out = []
    for f in fits:
        rows = (owned_miss_rows_heat(f, span=spans[f.rank], heat=heat, ids_per_step=extend_ids)
                if heat is not None and spans is not None
                else owned_miss_rows(f, num_experts=num_experts, ids_per_step=extend_ids))
        out.append(rows * int(n_layers) * float(row_ms[f.rank]))
    return tuple(out)


def owned_rank_key(ms: Sequence[float]) -> Tuple[Tuple[float, ...], float]:
    """How the owned solve ranks two forms by their T_r -- the T_r sorted
    descending and compared lexicographically (leximax: the max first, then
    the next-worst rank, ...), then the sum.

    The old key was (max, sum). Whenever the host binds the max (every NF
    boot of 29./30.09.: TP0 35.92 ms at bs1), every worker split ties on it,
    and the sum cannot break the tie: the KV rows one 3080 gives up are the
    rows the other takes, at the same cost per row (y3j 09291933 [7.35, 26.11]
    and korr 09292034 [5.17, 28.29] both 33.46; 09300002 [5.17, 30.46] vs
    [7.35, 28.28], both 35.63). The pick fell to rounding and to the lexical
    order of the share vector -- the KV onto TP2 up to its x1 edge, TP2's
    FR_D 0.393 -> 0.256 (62 -> 40 D-resident experts). bs1 did not move; from
    bs2 on TP2 missed 2.5x (1.1 -> 2.2-3.8 per layer and forward at bs3, same
    replayed load) and bound the synchronized round: bs3 42 -> 55-61 ms. The
    next-worst rank is the one that binds as the seats fill, so it breaks the
    tie; the bs1 objective (the max) is untouched."""
    v = tuple(sorted((round(float(x), 9) for x in ms), reverse=True))
    return v, round(float(sum(ms)), 9)


def _compositions(total: int, parts: int, step: int):
    if parts == 1:
        yield (int(total),)
        return
    for t in range(0, int(total) + 1, int(step)):
        for rest in _compositions(int(total) - t, parts - 1, step):
            yield (t,) + rest


def owned_ratio_vectors(base: Sequence[int], host: int, *, step: int = OWNED_RATIO_STEP,
                        max_shift: Optional[int] = None) -> Tuple[Tuple[int, ...], ...]:
    """S3f: every ownership vector with the host's entry raised by a
    multiple of ``step`` taken from the workers in steps of ``step`` (the sum
    stays; no worker below 1). ``max_shift`` defaults to half the workers'
    ownership."""
    base = [int(x) for x in base]
    workers = [r for r in range(len(base)) if r != host]
    cap = sum(base[w] for w in workers) // 2 if max_shift is None else int(max_shift)
    out = []
    for shift in range(0, cap + 1, int(step)):
        for take in _compositions(shift, len(workers), step):
            vec = list(base)
            vec[host] += shift
            for w, t in zip(workers, take):
                vec[w] -= t
            if all(vec[w] >= 1 for w in workers):
                out.append(tuple(vec))
    return tuple(out)


def owned_ratio_vectors_free(base: Sequence[int], *, step: int = OWNED_RATIO_STEP,
                             max_shift: Optional[int] = None) -> Tuple[Tuple[int, ...], ...]:
    """S3f: EVERY ownership vector around ``base``
    -- each entry moved by a multiple of ``step`` in either direction, at
    most ``max_shift`` per rank (default: half the workers' ownership, the
    old host-only bound), the sum kept, no rank below 1. The host may GIVE
    ownership and the workers may trade among themselves; the host-only
    space (:func:`owned_ratio_vectors`) was a search bound, not physics.
    Ordered by the ownership moved (sum |delta| / 2), then lexically."""
    base = [int(x) for x in base]
    n = len(base)
    total = sum(base)
    cap = (sum(base) - max(base)) // 2 if max_shift is None else int(max_shift)
    st = int(step)
    ranges = [[base[r] + d for d in range(-(cap // st) * st, cap + 1, st) if base[r] + d >= 1]
              for r in range(n)]
    out = []

    def _rec(r, acc, used):
        if r == n - 1:
            last = total - used
            if last in set(ranges[r]):
                out.append(tuple(acc + [last]))
            return
        for v in ranges[r]:
            _rec(r + 1, acc + [v], used + v)

    _rec(0, [], 0)
    out.sort(key=lambda v: (sum(abs(a - b) for a, b in zip(v, base)), v))
    return tuple(out)


#: release 1022 (2..7 cards must go): above this rank count the ownership search runs over CLASSES of ranks, not over every rank.  The full lattice grows
#: with the rank count (about 55^(N-1) vectors at the 8-unit step; the launcher dry run of NF on 5 identical cards did not finish in 300 s).  Ranks whose own inputs
#: are identical (card, budget, fixed posts, miss and extend cost) are one class and move together, so N identical cards are a search over the host and ONE worker
#: class (the host differs by role), mixed cards over the number of card types.  N <= OWNED_CLASS_MIN_RANKS runs the exact search of before, bit for bit.
#: nfblock 1022: 3 (was 4).  NF on 4 identical 3090s ran the exact lattice, 4.48 M candidates per owned solve, one solve per pass (card / map / dry, LRU
#: rounds): 655 s for one dry run.  With the classes 4 ranks are host + one class per worker kind (4 x 3090: workers 1-2 and the last worker), the
#: 3-rank boards (the rig, 3 x 3090) keep the exact search bit for bit.
OWNED_CLASS_MIN_RANKS = 3


def owned_rank_classes(fits: Sequence["DRankResidency"], host: int,
                       miss_ms_rank: Optional[Sequence[float]] = None,
                       extend_row_ms: Optional[Sequence[float]] = None) -> List[List[int]]:
    """Rank classes of the owned search: the host alone, the workers grouped by everything that prices a rank on its own (budget, fixed posts, slot MiB,
    draft vocab delta, miss cost, extend cost; NOT the expert MiB, they follow the ownership the search moves).  Ranks of one class are interchangeable, so the search moves them together."""
    cls: Dict[Tuple[Any, ...], List[int]] = {}
    for f in fits:
        r = int(f.rank)
        if r == host:
            continue
        key = (round(float(f.budget_mib), 3), round(float(f.fixed_mib), 3), round(float(f.slot_mib), 6),
               round(float(f.draft_vocab_delta_mib), 3),
               None if miss_ms_rank is None else round(float(miss_ms_rank[r]), 9),
               None if extend_row_ms is None else round(float(extend_row_ms[r]), 9))
        cls.setdefault(key, []).append(r)
    return [[int(host)]] + [sorted(v) for v in sorted(cls.values(), key=lambda v: v[0])]


def owned_ratio_vectors_classes(base: Sequence[int], groups: Sequence[Sequence[int]], *, step: int = OWNED_RATIO_STEP,
                                max_shift: Optional[int] = None, limit: int = 400000) -> Tuple[Tuple[int, ...], ...]:
    """The class-symmetric counterpart of :func:`owned_ratio_vectors_free`: one ownership value per CLASS (``groups``, host first), every member of a class holds it,
    the sum stays, no rank below 1.  The rounding residue of the base (its members differ by an expert or two) stays on the first member of the largest class, so
    the lattice is the same lattice, one dimension per class.  ``step`` doubles until the lattice has at most ``limit`` vectors (mixed cards with many types)."""
    base = [int(x) for x in base]
    total = sum(base)
    gs = [[int(r) for r in g] for g in groups]
    gbase = [sum(base[r] for r in g) // len(g) for g in gs]
    big = max(range(len(gs)), key=lambda i: len(gs[i]))
    resid = total - sum(len(g) * b for g, b in zip(gs, gbase))
    st = int(step)
    cap0 = (total - max(base)) // 2 if max_shift is None else int(max_shift)

    def _ranges(st_):
        out = []
        for g, b in zip(gs, gbase):
            vals = [b + d for d in range(-(cap0 // st_) * st_, cap0 + 1, st_) if b + d >= 1]
            out.append(vals)
        return out

    rng = _ranges(st)
    while True:
        est = 1
        for r_ in rng[:-1]:
            est *= max(1, len(r_))
        if est <= limit or st >= total:
            break
        st *= 2
        rng = _ranges(st)
    k = [len(g) for g in gs]
    out = []

    def _rec(i, acc, used):
        if i == len(gs) - 1:
            rest = total - resid - used
            if rest % k[i] == 0 and (rest // k[i]) in set(rng[i]):
                out.append(acc + [rest // k[i]])
            return
        for v in rng[i]:
            _rec(i + 1, acc + [v], used + k[i] * v)

    _rec(0, [], 0)
    vecs = []
    for vals in out:
        vec = list(base)
        for g, v in zip(gs, vals):
            for r in g:
                vec[r] = v
        vec[gs[big][0]] += resid
        if all(x >= 1 for x in vec):
            vecs.append(tuple(vec))
    vecs.sort(key=lambda v: (sum(abs(a - b) for a, b in zip(v, base)), v))
    return tuple(dict.fromkeys(vecs))


def owned_share_vectors_classes(n: int, host: int, groups: Sequence[Sequence[int]], grid: int, step: int) -> List[Tuple[int, ...]]:
    """The workers' KV shares (host 0) with one share value per worker CLASS, in ``grid`` units stepped by ``step``: sum over the classes of size x share = ``grid``."""
    wg = [list(g) for g in groups if host not in g]
    out: List[Tuple[int, ...]] = []

    def _rec(i, acc, used):
        if i == len(wg) - 1:
            rest = int(grid) - used
            if rest >= 0 and rest % len(wg[i]) == 0 and (rest // len(wg[i])) % int(step) == 0:
                out.append(tuple(acc + [rest // len(wg[i])]))
            return
        for v in range(0, int(grid) // len(wg[i]) + 1, int(step)):
            if used + len(wg[i]) * v <= int(grid):
                _rec(i + 1, acc + [v], used + len(wg[i]) * v)

    _rec(0, [], 0)
    full = []
    for vals in out:
        vec = [0] * n
        for g, v in zip(wg, vals):
            for r in g:
                vec[r] = v
        full.append(tuple(vec))
    if not full and wg:
        # nfblock 1022: a worker class whose size does not divide the grid in ``step`` units (5 or 6 IDENTICAL workers on 64 units) had NO share
        # vector at all -- the owned solve then saw 0 candidates and refused (D-BUDGET).  Latent: the N x 3090 boards split their workers into two
        # classes (middle / last, the borrowed role reference), each of a divisible size.  Same rule as the ownership classes: every class
        # takes a TOTAL in ``step`` units and splits it as evenly as integers allow (the members differ by at most one unit).  Only reached where the
        # stepped enumeration above is empty, so every count it served stays bit for bit.
        tot: List[Tuple[int, ...]] = []

        def _tot(i, acc, used):
            if i == len(wg) - 1:
                rest = int(grid) - used
                if rest >= 0:
                    tot.append(tuple(acc + [rest]))
                return
            for t in range(0, int(grid) + 1, int(step)):
                if used + t <= int(grid):
                    _tot(i + 1, acc + [t], used + t)

        _tot(0, [], 0)
        for totals in tot:
            vec = [0] * n
            for g, t in zip(wg, totals):
                q, rem = divmod(int(t), len(g))
                for j, r in enumerate(g):
                    vec[r] = q + (1 if j < rem else 0)
            full.append(tuple(vec))
    return full


def solve_owned_cut(
    solve_at: Callable[[Sequence[int], Optional[Sequence[int]]], Sequence["DRankResidency"]],
    base_ratios: Sequence[int],
    host: int,
    *,
    num_experts: int,
    n_layers: int,
    ids_per_step: int,
    miss_ms: Tuple[float, float] = OWNED_MISS_MS_PER_ROW_SEED,
    grid: int = KV_TOKEN_SHARE_GRID,
    ratio_step: int = OWNED_RATIO_STEP,
    share_step: int = OWNED_SHARE_STEP,
    max_shift: Optional[int] = None,
    card_rows: Optional[Callable[[Sequence["DRankResidency"]], Optional[Sequence[int]]]] = None,
    fa_layers: int = 0,
    rows_per_round: int = 1,
    forced_shares: Optional[Sequence[float]] = None,
    x1_scope: str = "workers",
    bs_weights: Optional[Sequence[Tuple[int, float]]] = None,
    miss_ms_rank: Optional[Sequence[float]] = None,
    x1_bs: Sequence[int] = OWNED_X1_BS,
    heat: Optional[Sequence[float]] = None,
    seats_cap: int = 0,
    waves_cap: int = 0,
    stage_tokens: int = 0,
    stage_row_bytes: int = 0,
    stage_floor_tokens: int = 0,
    switch_gain: float = 0.0,
    extend_row_ms: Optional[Sequence[float]] = None,
    extend_ids: int = 0,
    extend_per_round: float = 0.0,
) -> OwnedCut:
    """S3f: ownership, token cut and FR_D in one solve.

    ``solve_at(ratios, shares)`` is the D budget solve for one ownership
    vector and one share vector (``None`` = no cut, Form A). The host's
    share is 0 (the target form); the workers' shares run over the grid in
    ``share_step``s, the ownership over :func:`owned_ratio_vectors`.

    Objective (plan_s3_251 §1, not S2b's max-min): the smallest max_r T_r
    of :func:`owned_round_ms` at bs1, ties by the next-worst rank
    (:func:`owned_rank_key`), then by the sum, then by the smaller
    ownership move. Feasible: every rank has an edge with room for its
    scratch plus two rows, and the x1 rule -- no worker carries more miss
    time than it does in Form A with the stated ownership (the workers are
    the critical path, H28/H29; the cut must not buy host rows with worker
    residency). FR_D is every rank's edge at the chosen form.

    ``card_rows(fits)`` (optional) is the CARD's edge per rank (H33 / the
    rc12c ledger, W130): the rank's edge is the smaller of budget and card,
    so the solve never picks a form the card check then refuses.

    01.10. (owned cut from the profiles): ``bs_weights`` ((bs, weight), ...)
    makes the objective the decode mix the line runs -- sum over bs of
    weight x max_r T_r(bs), T_r(bs) with bs x the ids and verify rows of one
    seat -- instead of bs1 alone (agent load holds D at bs2-3; bs1 was 11 %
    of the steady rounds on y6k). The x1 guard then holds at every bs of
    ``x1_bs`` ("nothing slows bs1/bs2"). ``miss_ms_rank`` prices each rank at
    its own card's measured cost per missed row. Without both the solve is
    the bs1 solve as before.

    01.10. (y6n): with ``seats_cap`` and ``waves_cap`` every
    candidate must hold :func:`owned_wave_floor` -- the pool step and the
    wave floor at the line's wave cap with the top KV stage
    (``stage_tokens`` above S0 at ``stage_row_bytes`` per stage row) mapped;
    a form that needs more waves or a lower top stage is not tragbar. With
    ``switch_gain`` > 0 the solve keeps the base ownership unless the best
    other one is more than that fraction faster (weighted round).

    S54 (19.10.): with ``extend_row_ms`` (each rank's link cost per expert
    row and layer, :func:`owned_extend_row_ms`), ``extend_ids`` and
    ``extend_per_round`` > 0 the objective adds the D extend's expert copy,
    ``extend_per_round x max_r X_r`` (:func:`owned_extend_ms`) -- D's time per
    decode round including its share of the extends, the extend priced at
    the slowest rank's link. ``x1_scope='sync'`` holds x1 on the synchronized
    round (max over all ranks) at every x1 bs and on the extend's max, against
    Form A; a form that misses it ranks behind, it is not refused.
    """
    base = tuple(int(x) for x in base_ratios)
    if bs_weights:
        _bsw = tuple((int(b), float(w)) for b, w in bs_weights if float(w) > 0)
    else:
        _bsw = ((1, 1.0),)
    _bss = tuple(sorted({b for b, _ in _bsw} | {1}))
    _x1_set = {int(x) for x in x1_bs}
    _x1_bss = tuple(b for b in _bss if b in _x1_set) if bs_weights else (1,)

    def _edge(fits):
        cap = card_rows(fits) if card_rows is not None else None
        out = []
        for i, f in enumerate(fits):
            rows = int(f.ceiling_max_rows)
            if cap is not None and i < len(cap):
                rows = min(rows, int(cap[i]))
            E, S = int(f.local_experts), int(f.scratch_rows)
            frac = largest_fraction_for_rows(local_experts=E, scratch_rows=S, max_rows=rows)
            out.append(_EdgeFit(rank=f.rank, local_experts=E, scratch_rows=S,
                                ceiling_max_rows=rows, ceiling_fraction=frac,
                                trim_cell=_edge_trim_cell(f, host)))
        return tuple(out)

    n = len(base)
    workers = [r for r in range(n) if r != host]
    kw = dict(host=host, num_experts=num_experts, n_layers=n_layers, miss_ms=miss_ms,
              fa_layers=fa_layers, miss_ms_rank=miss_ms_rank, heat=heat)

    def _by_bs(fits, shares, merged, rat):
        # T_r per batch size: bs seats route bs x ids and verify bs x rows
        spans = owned_spans(rat, num_experts) if heat is not None else None
        return {b: owned_round_ms(fits, shares=shares, merged=merged,
                                  ids_per_step=int(ids_per_step) * b,
                                  rows_per_round=int(rows_per_round) * b, spans=spans, **kw)
                for b in _bss}

    _ext_on = (extend_row_ms is not None and float(extend_per_round) > 0
               and int(extend_ids) > 0 and len(extend_row_ms) == n)

    def _ext(fits, rat):
        if not _ext_on:
            return ()
        spans = owned_spans(rat, num_experts) if heat is not None else None
        return owned_extend_ms(fits, num_experts=num_experts, n_layers=n_layers,
                               extend_ids=int(extend_ids), row_ms=extend_row_ms, heat=heat,
                               spans=spans)

    def _objective(by, ext=()):
        return (sum(w * max(by[b]) for b, w in _bsw)
                + (float(extend_per_round) * max(ext) if _ext_on and ext else 0.0))

    base_fits_raw = tuple(solve_at(base, None))
    base_fits = _edge(base_fits_raw)
    # Form A: the host attends over the whole KV, no merge
    base_by = _by_bs(base_fits, tuple(1 if r == host else 0 for r in range(len(base))), False,
                     base)
    base_ext = _ext(base_fits, base)
    base_ms = base_by[1]
    shares_list = []
    forced = forced_shares is not None
    if forced:
        vec = [float(x) for x in forced_shares]
        if len(vec) != n or vec[host] != 0 or sum(vec) <= 0:
            raise ValueError("solve_owned_cut: forced shares %r need %d ranks and host "
                             "share 0" % (forced_shares, n))
        tot = sum(vec)
        shares_list.append(tuple(int(round(x * int(grid) / tot)) for x in vec))
    else:
        _groups = None
        if n > OWNED_CLASS_MIN_RANKS:
            _groups = owned_rank_classes(base_fits_raw, host, miss_ms_rank, extend_row_ms)
        if _groups is not None and len(_groups) < n:
            shares_list.extend(owned_share_vectors_classes(n, host, _groups, int(grid), int(share_step)))
        else:
            _groups = None
            for take in _compositions(int(grid), len(workers), int(share_step)):
                vec = [0] * n
                for w, t in zip(workers, take):
                    vec[w] = t
                shares_list.append(tuple(vec))
    import time as _time

    t0 = _time.monotonic()
    solves = 0
    # a rank's edge and T_r depend on its own (ownership, share) only -- the
    # budget and the card are per rank; the expert span is the ratio's share
    # of the (fixed) sum, up to rounding. The memo keeps one budget solve per
    # (rank, ownership, share); the chosen form is re-solved exactly below.
    memo: Dict[Tuple[int, int, int], Tuple["_EdgeFit", Dict[int, float], float]] = {}

    def _exact(rat, sh):
        nonlocal solves
        solves += 1
        fits = _edge(tuple(solve_at(rat, sh)))
        return fits, _by_bs(fits, sh, True, rat), _ext(fits, rat)

    def _terms(rat, sh):
        keys = [(r, int(rat[r]), int(sh[r])) for r in range(n)]
        if any(k not in memo for k in keys):
            fits, by, ext = _exact(rat, sh)
            for i, (k, f) in enumerate(zip(keys, fits)):
                memo[k] = (f, {b: by[b][i] for b in _bss}, ext[i] if ext else 0.0)
        return [memo[k] for k in keys]

    guard_on = int(seats_cap) > 0 and int(waves_cap) > 0
    guard_refused = 0

    def _raise_of(fits):
        return owned_scratch_raise(
            fits, ids_cap=int(ids_per_step) * int(seats_cap), waves=int(waves_cap),
            stage_tokens=int(stage_tokens), stage_row_bytes=int(stage_row_bytes),
            stage_floor_tokens=int(stage_floor_tokens))

    def _verdict(fits, by, ext=()):
        nonlocal guard_refused
        if any(f.ceiling_fraction is None or f.ceiling_max_rows < f.scratch_rows + 2
               for f in fits):
            return None
        if guard_on and _raise_of(fits) is None:
            guard_refused += 1
            return None
        if x1_scope == "sync":
            # S54: the synchronized round and the extend, max over ALL ranks
            return (all(max(by[b]) <= max(base_by[b]) + 1e-9 for b in _x1_bss)
                    and (not _ext_on or not ext or max(ext) <= max(base_ext) + 1e-9))
        x1 = not any(by[b][w] > base_by[b][w] + 1e-9 for b in _x1_bss for w in workers)
        if not x1 and not forced and x1_scope != "round":
            return None
        return x1

    def _key(x1, by, move, rat, sh, ext=()):
        # bs1 alone: the weighted term is constant, the order is the old
        # (x1, leximax, sum, move) one
        obj = round(_objective(by, ext), 9) if (bs_weights or _ext_on) else 0.0
        return (0 if (x1 or not ranks_x1) else 1, obj, owned_rank_key(by[1]), move,
                tuple(rat), tuple(sh))

    # round guard: x1 is reported, the synchronized round alone ranks
    ranks_x1 = x1_scope != "round"

    ranked = []
    cand = feas = 0
    _vecs = (owned_ratio_vectors_classes(base, _groups, step=ratio_step, max_shift=max_shift)
             if (not forced and _groups is not None) else owned_ratio_vectors_free(base, step=ratio_step, max_shift=max_shift))
    for rat in _vecs:
        move = sum(abs(a - b) for a, b in zip(rat, base)) // 2
        for sh in shares_list:
            cand += 1
            terms = _terms(rat, sh)
            fits = tuple(f for f, _, _ in terms)
            by = {b: tuple(t[b] for _, t, _ in terms) for b in _bss}
            ext = tuple(x for _, _, x in terms) if _ext_on else ()
            x1 = _verdict(fits, by, ext)
            if x1 is None:
                continue
            feas += 1
            # forced: a form keeping x1 wins over one that breaks it
            ranked.append(_key(x1, by, move, rat, sh, ext))
    ranked.sort()
    best = None
    for key in ranked[:OWNED_EXACT_CHECKS]:
        rat, sh = key[4], key[5]
        fits, by, ext = _exact(rat, sh)
        x1 = _verdict(fits, by, ext)
        if x1 is None:
            continue
        exact_key = _key(x1, by, key[3], rat, sh, ext)
        if best is None or exact_key < best[0]:
            best = (exact_key, rat, sh, fits, by, ext)
        if best is not None and best[0][:3] <= key[:3]:
            break  # no later estimate can beat the exact best
    stayed = False
    other_obj = 0.0
    if best is not None and float(switch_gain) > 0 and tuple(best[1]) != base:
        # the best form that keeps the base ownership (any cut): the vector
        # moves only for more than switch_gain of the weighted round
        stay = None
        for key in ranked:
            if tuple(key[4]) != base:
                continue
            fits_s, by_s, ext_s = _exact(key[4], key[5])
            x1_s = _verdict(fits_s, by_s, ext_s)
            if x1_s is None:
                continue
            k_s = _key(x1_s, by_s, key[3], key[4], key[5], ext_s)
            if k_s[0] > best[0][0]:
                continue  # x1 lost: never trade x1 for staying
            stay = (k_s, key[4], key[5], fits_s, by_s, ext_s)
            break
        if stay is not None:
            other_obj = _objective(best[4], best[5])
            if other_obj > _objective(stay[4], stay[5]) * (1.0 - float(switch_gain)):
                best, stayed = stay, True
    elapsed = _time.monotonic() - t0
    _bs_rec = tuple(_bsw) if bs_weights else ()
    _base_by_t = tuple((b, tuple(base_by[b])) for b in _bss)
    _guard = ((("seats", int(seats_cap)), ("waves", int(waves_cap)),
               ("stage_tokens", int(stage_tokens)), ("stage_row_bytes", int(stage_row_bytes)))
              + ((("stage_floor_tokens", int(stage_floor_tokens)),)
                 if int(stage_floor_tokens) > 0 else ())
              if guard_on else ())
    if best is None:
        return OwnedCut(ratios=(), cut=(), fractions=(), fits=(), round_ms=(),
                        base_ratios=base, base_round_ms=base_ms, candidates=cand, feasible=0,
                        solves=solves, elapsed_s=round(elapsed, 2),
                        base_round_ms_by_bs=_base_by_t, bs_weights=_bs_rec,
                        base_objective_ms=_objective(base_by, base_ext),
                        guard_refused=guard_refused, guard=_guard,
                        base_extend_ms=tuple(base_ext),
                        extend_per_round=float(extend_per_round) if _ext_on else 0.0)
    key, rat, sh, fits, by, ext = best
    fr = tuple(float(f.ceiling_fraction) for f in fits)
    raise_ = _raise_of(fits) if guard_on else None
    if raise_ is not None and any(raise_):
        # the rows stay, the split moves: FR_D at the edge with the raised
        # scratch (the miss model prices rows, not the split -- T_r unchanged)
        fr = tuple(float(largest_fraction_for_rows(
            local_experts=int(f.local_experts), scratch_rows=int(f.scratch_rows) + int(a),
            max_rows=int(f.ceiling_max_rows)) or 0.0) for f, a in zip(fits, raise_))
    return OwnedCut(ratios=tuple(rat), cut=tuple(sh), fractions=fr, fits=(), round_ms=by[1],
                    base_ratios=base, base_round_ms=base_ms, candidates=cand, feasible=feas,
                    forced=forced, x1_ok=key[0] == 0, solves=solves,
                    elapsed_s=round(elapsed, 2),
                    round_ms_by_bs=tuple((b, tuple(by[b])) for b in _bss),
                    base_round_ms_by_bs=_base_by_t, bs_weights=_bs_rec,
                    objective_ms=_objective(by, ext),
                    base_objective_ms=_objective(base_by, base_ext),
                    guard_refused=guard_refused, guard=_guard, stayed=stayed,
                    best_other_objective_ms=other_obj,
                    scratch_raise=tuple(raise_) if raise_ is not None and any(raise_) else (),
                    extend_ms=tuple(ext), base_extend_ms=tuple(base_ext),
                    extend_per_round=float(extend_per_round) if _ext_on else 0.0)


class OwnedBase(msgspec.Struct, frozen=True, kw_only=True):
    """01.10.: the Form-A ownership the planner derived (no hand base)."""

    ratios: Tuple[int, ...]
    seed: Tuple[int, ...]
    round_ms_by_bs: Tuple[Tuple[int, Tuple[float, ...]], ...]
    objective_ms: float
    seed_objective_ms: float
    iterations: int
    candidates: int
    solves: int


def derive_owned_base(
    solve_at: Callable[[Sequence[int], Optional[Sequence[int]]], Sequence["DRankResidency"]],
    seed_ratios: Sequence[int],
    host: int,
    *,
    num_experts: int,
    n_layers: int,
    ids_per_step: int,
    miss_ms: Tuple[float, float] = OWNED_MISS_MS_PER_ROW_SEED,
    miss_ms_rank: Optional[Sequence[float]] = None,
    card_rows: Optional[Callable[[Sequence["DRankResidency"]], Optional[Sequence[int]]]] = None,
    fa_layers: int = 0,
    rows_per_round: int = 1,
    bs_weights: Optional[Sequence[Tuple[int, float]]] = None,
    ratio_step: int = OWNED_RATIO_STEP,
    max_iter: int = 8,
    heat: Optional[Sequence[float]] = None,
    extend_row_ms: Optional[Sequence[float]] = None,
    extend_ids: int = 0,
    extend_per_round: float = 0.0,
) -> OwnedBase:
    """01.10. (the planner proposes the expert split from the hardware
    and model profile, not a hand value): the Form-A ownership -- no KV cut,
    the host attends over the whole KV -- that minimises the decode-mix
    round (sum over bs of weight x max_r T_r(bs)), every rank at its edge.
    The search walks the WHOLE ownership grid (:func:`owned_ratio_vectors_free`
    with no shift bound: every vector of the seed's sum on its ``ratio_step``
    lattice, no rank below 1) -- a bounded neighbourhood stopped in local
    optima that depended on the seed (01.10. rechnung: seeds 183,137,168 /
    240,100,148 ended 5 ms apart). The seed fixes only the sum and the
    lattice phase; single-expert steps around the lattice optimum then refine
    it (``max_iter`` rounds). The owned solve holds its x1 guard against
    THIS form, not against a stated vector. S54: with the extend term on
    (as in :func:`solve_owned_cut`) the round adds ``extend_per_round x
    max_r X_r``."""
    ext_on = (extend_row_ms is not None and float(extend_per_round) > 0
              and int(extend_ids) > 0 and len(extend_row_ms) == len(seed_ratios))
    bsw = (tuple((int(b), float(w)) for b, w in bs_weights if float(w) > 0)
           if bs_weights else ((1, 1.0),))
    bss = tuple(sorted({b for b, _ in bsw} | {1}))
    n = len(seed_ratios)
    shares = tuple(1 if r == host else 0 for r in range(n))
    solves = 0
    cand = 0
    memo: Dict[Tuple[int, ...], Optional[Tuple[Dict[int, Tuple[float, ...]], float]]] = {}

    def _eval(rat):
        nonlocal solves
        rat = tuple(int(x) for x in rat)
        if rat in memo:
            return memo[rat]
        solves += 1
        fits = tuple(solve_at(rat, None))
        cap = card_rows(fits) if card_rows is not None else None
        edged = []
        for i, f in enumerate(fits):
            rows = int(f.ceiling_max_rows)
            if cap is not None and i < len(cap):
                rows = min(rows, int(cap[i]))
            E, S = int(f.local_experts), int(f.scratch_rows)
            frac = largest_fraction_for_rows(local_experts=E, scratch_rows=S, max_rows=rows)
            if frac is None or rows < S + 2:
                memo[rat] = None
                return None
            edged.append(_EdgeFit(rank=f.rank, local_experts=E, scratch_rows=S,
                                  ceiling_max_rows=rows, ceiling_fraction=frac))
        by = {b: owned_round_ms(edged, host=host, num_experts=num_experts,
                                ids_per_step=int(ids_per_step) * b, n_layers=n_layers,
                                miss_ms=miss_ms, miss_ms_rank=miss_ms_rank, heat=heat,
                                spans=owned_spans(rat, num_experts) if heat is not None else None,
                                shares=shares, fa_layers=fa_layers,
                                rows_per_round=int(rows_per_round) * b, merged=False)
              for b in bss}
        obj = sum(w * max(by[b]) for b, w in bsw)
        if ext_on:
            obj += float(extend_per_round) * max(owned_extend_ms(
                edged, num_experts=num_experts, n_layers=n_layers, extend_ids=int(extend_ids),
                row_ms=extend_row_ms, heat=heat,
                spans=owned_spans(rat, num_experts) if heat is not None else None))
        memo[rat] = (by, obj)
        return memo[rat]

    def _rank(rat):
        got = _eval(rat)
        if got is None:
            return None
        by, obj = got
        return (round(obj, 9), owned_rank_key(by[1]),
                sum(abs(a - b) for a, b in zip(rat, seed_ratios)), tuple(rat))

    seed = tuple(int(x) for x in seed_ratios)
    center = seed
    best = _rank(center)
    # the whole lattice once, then single-expert steps around the best until
    # nothing moves (the lattice phase must not pick the optimum)
    it = 0
    _big = n > OWNED_CLASS_MIN_RANKS
    _lattice = None
    if _big:
        _g = owned_rank_classes(tuple(solve_at(seed, None)), host, miss_ms_rank=miss_ms_rank, extend_row_ms=extend_row_ms if ext_on else None)
        if len(_g) < n:
            _lattice = owned_ratio_vectors_classes(center, _g, step=ratio_step, max_shift=sum(seed))
        else:
            _big = False
    if _lattice is None:
        _lattice = owned_ratio_vectors_free(center, step=ratio_step, max_shift=sum(seed))
    for rat in _lattice:
        cand += 1
        k = _rank(rat)
        if k is not None and (best is None or k < best):
            best = k
    while best is not None and it < int(max_iter):
        it += 1
        moved = False
        for rat in owned_ratio_vectors_free(best[3], step=1, max_shift=(min(int(ratio_step), 2) if _big else int(ratio_step))):
            cand += 1
            k = _rank(rat)
            if k is not None and k < best:
                best, moved = k, True
        if not moved:
            break
    if best is None:
        raise ValueError("derive_owned_base: no Form-A ownership around %s has an edge on "
                         "every rank" % (list(seed),))
    by, obj = memo[best[3]]
    seed_got = _eval(seed)
    return OwnedBase(ratios=best[3], seed=seed,
                     round_ms_by_bs=tuple((b, tuple(by[b])) for b in bss),
                     objective_ms=obj,
                     seed_objective_ms=seed_got[1] if seed_got is not None else float("inf"),
                     iterations=it, candidates=cand, solves=solves)


class _EdgeFit(NamedTuple):
    """S3f: a rank's edge as the owned solve sees it (min of budget and
    card rows)."""

    rank: int
    local_experts: int
    scratch_rows: int
    ceiling_max_rows: int
    ceiling_fraction: Optional[float]
    #: bytes per global token a KV stage above S0 maps on this rank
    #: (:func:`kv_stage_trim_cell`; 0 = no KV here)
    trim_cell: int = 0


def _edge_trim_cell(fit, host: int) -> int:
    """:func:`kv_stage_trim_cell` for a budget fit that may not carry the KV
    fields (the owned solve's test edges): 0 then."""
    if int(fit.rank) == int(host):
        return int(getattr(fit, "kv_cell_bytes", 0) or 0)
    return int(getattr(fit, "kv_stage_cell_bytes", 0) or 0)


#: 01.10. (y6n): the gain the owned solve needs over the base ownership
#: before it moves the vector -- 3 % of the binding (weighted) miss time; a
#: smaller gain is inside the boot-to-boot spread and keeps the base
OWNED_SWITCH_GAIN = 0.03


def owned_wave_floor(
    fits: Sequence["_EdgeFit"], *, ids_cap: int, waves: int, stage_tokens: int = 0,
    stage_row_bytes: int = 0, stage_floor_tokens: int = 0,
) -> Tuple[str, ...]:
    """01.10. (y6n): the hard limits of a D form the owned solve
    may pick, ONE formula with the launcher's S3g floor
    (``launcher.rank_wave_floor`` over ``kv_stage_table``): at the seat cap a
    captured step routes D_r = min(ids_cap, E - R) ids over the rank's rows at
    the TOP KV stage, C_r - ceil(stage_tokens x trim_cell / stage_row), in at
    most ``waves`` waves (the H95 cap the line runs, not a raised one). A rank
    without KV keeps its whole scratch (the H95 pool step, D <= W x C). The
    top stage alone decides whether every seat count reaches it; with a floor
    ladder (``stage_floor_tokens`` = the KV span between the floor and S0, born
    unmapped) its rows count from the floor minus the rows that span funds
    (:func:`kv_stage_net_rows`) -- the floor rows do NOT fully fund themselves
    when the span is not whole rows (y6n 01.10., TP2: 12 rows, not 11).

    y6n (desk/nf-y6n-1001 @ b0bf738b39, dry run): 190,127,171 / cut
    0,52,12 gave TP1 E 134, R 64, C 44, trim cell 9984 B -> 21 rows at
    524288 tokens, D 70 > 2 x 21: four waves and the top stage 7 (262144
    tokens) for the whole group. Returns one entry per breaking rank."""
    out = []
    for f in fits:
        E, C = int(f.local_experts), int(f.scratch_rows)
        R = max(int(f.ceiling_max_rows) - C, 0)
        d = min(int(ids_cap), max(E - R, 0))
        cell = int(getattr(f, "trim_cell", 0) or 0)
        stage = kv_stage_net_rows(int(stage_tokens), int(stage_floor_tokens), cell,
                                  int(stage_row_bytes)) if int(stage_tokens) > 0 else 0
        cap = C - stage
        if cap <= 0 or d > int(waves) * cap:
            out.append("rang%d D %d > %d x (%d - %d Stufenzeilen) = %d"
                       % (int(f.rank), d, int(waves), C, stage, int(waves) * max(cap, 0)))
    return tuple(out)


def owned_scratch_raise(
    fits: Sequence["_EdgeFit"], *, ids_cap: int, waves: int, stage_tokens: int = 0,
    stage_row_bytes: int = 0, stage_floor_tokens: int = 0,
) -> Optional[Tuple[int, ...]]:
    """01.10. (y6n): the scratch each rank needs so that :func:`owned_wave_floor`
    holds at its edge -- the rows stay (budget and card fix ``R + S``), the
    split moves from resident to scratch, as the #251c LRU floor does
    (``launcher`` "the planner lowers FR_D, the rows go from resident to
    Scratch"). Per rank the smallest C >= the given scratch with
    min(ids_cap, E - rows + C) <= W x (C - stage rows), i.e.
    C >= min(ceil((E - rows + W x stage) / (W - 1)), stage + ceil(ids_cap / W));
    returns the raise per rank (0 = holds as given), None when a rank cannot
    hold it with R >= 0 (the form is not tragbar at this wave cap)."""
    W = int(waves)
    out = []
    for f in fits:
        E, C, rows = int(f.local_experts), int(f.scratch_rows), int(f.ceiling_max_rows)
        cell = int(getattr(f, "trim_cell", 0) or 0)
        stage = kv_stage_net_rows(int(stage_tokens), int(stage_floor_tokens), cell,
                                  int(stage_row_bytes)) if int(stage_tokens) > 0 else 0
        gap = E - rows
        c2 = stage + -(-int(ids_cap) // max(W, 1))
        if W > 1:
            c1 = -(-(gap + W * stage) // (W - 1))
        else:
            c1 = 0 if gap + stage <= 0 else c2
        need = max(C, min(c1, c2), stage + 1)
        if need > rows or need > E:
            return None
        out.append(need - C)
    return tuple(out)


def owned_form_limits(env_d: Mapping[str, str], *, text_cfg: Mapping[str, object], terms,
                      seats: Optional[int], kv_tokens: int, rank_tp_ratio: str,
                      n_ranks: int) -> Dict[str, int]:
    """01.10. (y6n): the hard limits :func:`solve_owned_cut` holds every
    candidate to, from what the line runs: the seat cap, the H95 wave cap of
    --env-d (``FLLIPER_OPT_MOE_POOL_OVERFLOW_WAVES``, the derived 2 on
    nextflash -- never a raised one), and with the H95c seat VRAM armed the
    top KV stage (S0 + S0 x the last stage step, ``kv_stage_group``'s
    default) at the stage row the runtime unmaps (expert row minus its
    scales, :func:`seat_vram_form`)."""
    out = {"seats_cap": int(seats or 1), "waves_cap": int(pool_overflow_waves(env_d or {}))}
    armed = str((env_d or {}).get("FLLIPER_OPT_PDFLIP_D_SEAT_VRAM", "")).strip().lower() in (
        "1", "true", "yes", "on")
    row = float(getattr(terms, "expert_layer_weight_bytes", 0.0) or 0.0) / max(
        1, int(getattr(terms, "num_experts", 0) or 0))
    if armed and row > 0:
        form = seat_vram_form(text_cfg, ssm_dtype=None, rank_tp_ratio=str(rank_tp_ratio or ""),
                              n_ranks=int(n_ranks), expert_row_bytes=row,
                              moe_layers=int(terms.n_layers))
        small = int(form.small_row_bytes) if form is not None else 0
        out["stage_tokens"] = int(round(int(kv_tokens) * float(KV_STAGE_TOP_STEP)))
        out["stage_row_bytes"] = (int(round(row)) - small) * int(terms.n_layers)
        # 01.10. (y6n): the floor ladder below S0 (kv_stage_table's floor_tokens):
        # its unmapped span funds rounded-down rows, the top stage's rows count
        # from the floor -- as the launcher's table and the rank's cells do
        fl = owned_stage_floor_tokens(env_d)
        if 0 < fl < int(kv_tokens):
            out["stage_floor_tokens"] = int(kv_tokens) - fl
    return out


def owned_stage_floor_tokens(env_d: Mapping[str, str]) -> int:
    """FLLIPER_PDFLIP_D_KV_STAGE_FLOOR_TOKENS of the D group's env, else the
    environ default (the launcher's ``d_kv_stage_floor_tokens``)."""
    raw = (env_d or {}).get("FLLIPER_PDFLIP_D_KV_STAGE_FLOOR_TOKENS")
    if raw is None:
        from flliper.srt.environ import envs

        return max(0, int(envs.FLLIPER_PDFLIP_D_KV_STAGE_FLOOR_TOKENS.get() or 0))
    try:
        return max(0, int(float(str(raw).strip() or 0)))
    except ValueError:
        return 0


#: the last stage step of ``kv_stage_group`` (S0 x (1 + 1.0) = the top stage)
KV_STAGE_TOP_STEP = 1.0


def solve_d_rank_residency(
    *,
    budgets_mib: Sequence[float],
    fractions: Sequence[float],
    ratios: Sequence[float],
    scratch_rows: Sequence[int],
    staging_rows: int,
    num_experts: int,
    pad_rows: int,
    n_layers: int,
    slot_bytes: float,
    reference: DRankReference,
    vocab_mib: float,
    share_embed: bool,
    kv_tokens: int,
    kv_token_shares: Optional[Sequence[float]] = None,
    kv_dcp_cell_bytes: int = 0,
) -> Tuple[DRankResidency, ...]:
    """Per D-rank, the balance against SEIN's budget and the ceiling.

    Condition per rank r (MiB)::

        L x slot x buffer_rows(E_r, f_r, S_r) + fixed_r + vocab_delta_r
            + mamba_r + spec_r + activation_r + kv_tokens x cell_r
            <= budget_r

    ``vocab_delta_r`` is on the draft host ``-vocab`` if the reference
    held its own table and this boot shares it, ``+vocab`` in the
    reverse case, otherwise 0.

    ``kv_token_shares`` (ratio vector per rank) books the
    Voll-Attention KV (``kv_dcp_cell_bytes`` per token) after the token cut
    (:func:`kv_token_cut_cells`); without it the computation stays byte-identical.
    """
    n = len(budgets_mib)
    cut_cells: Optional[Tuple[float, ...]] = None
    cut_shares: Tuple[float, ...] = ()
    if kv_token_shares is not None:
        cut_cells = kv_token_cut_cells(reference, kv_token_shares, kv_dcp_cell_bytes)
        total = sum(float(s) for s in kv_token_shares)
        cut_shares = tuple(float(s) / total for s in kv_token_shares)
    ref_cells = reference_kv_cells_s0(reference)
    for name, vec in (
        ("fractions", fractions),
        ("ratios", ratios),
        ("scratch", scratch_rows),
        ("reference.fixed_mib", reference.fixed_mib),
    ):
        if len(vec) != n:
            raise ValueError(
                f"solve_d_rank_residency: {n} Budgets, aber {len(vec)} {name}"
            )
    spans = expert_span_by_rank(num_experts=num_experts, ratios=ratios)
    slot_mib = float(slot_bytes) / MIB
    # NF-GGUF G5: n_layers x MEAN row is exactly the SUM over layers -- and a D rank holds ALL layers
    # (``slot_bytes`` = the checkpoint's mean expert row over the same layers), so a mixed-quant
    # GGUF needs no per-layer vector here (calc.py: D delta 0). Only a P stage, which holds a
    # SLICE, does (expert_layer_rows.stage_total).
    layer_row_mib = float(n_layers) * slot_mib
    out: List[DRankResidency] = []
    for r in range(n):
        E = spans[r] + int(pad_rows)
        f = float(fractions[r])
        S = int(scratch_rows[r])
        error = ""
        try:
            rows = buffer_rows(local_experts=E, fraction=f, scratch_rows=S)
        except ValueError as exc:
            rows, error = -1, str(exc)
        delta = 0.0
        if r == reference.draft_host_rank and reference.draft_vocab_held != (
            not share_embed
        ):
            delta = (
                -float(vocab_mib) if reference.draft_vocab_held else float(vocab_mib)
            )
        cell = (
            float(ref_cells[r]) if cut_cells is None else cut_cells[r]
        )
        kv_mib = float(kv_tokens) * cell / MIB
        posts = (
            reference.fixed_mib[r]
            + delta
            + reference.mamba_mib[r]
            + reference.spec_mib[r]
            + reference.activation_mib[r]
            + kv_mib
        )
        max_rows = int(math.floor((float(budgets_mib[r]) - posts) / layer_row_mib))
        out.append(
            DRankResidency(
                rank=r,
                budget_mib=float(budgets_mib[r]),
                ratio=float(ratios[r]),
                span=spans[r],
                pad_rows=int(pad_rows),
                local_experts=E,
                scratch_rows=S,
                staging_rows=int(staging_rows),
                fraction=f,
                resident_rows=resident_rows(E, f) if f < 1.0 else E,
                buffer_rows=rows,
                buffer_error=error,
                n_layers=int(n_layers),
                slot_mib=slot_mib,
                expert_mib=max(rows, 0) * layer_row_mib,
                fixed_mib=float(reference.fixed_mib[r]),
                draft_vocab_delta_mib=delta,
                mamba_mib=float(reference.mamba_mib[r]),
                spec_mib=float(reference.spec_mib[r]),
                activation_mib=float(reference.activation_mib[r]),
                kv_tokens=int(kv_tokens),
                kv_cell_bytes=int(round(cell)),
                kv_mib=kv_mib,
                ceiling_fraction=largest_fraction_for_rows(
                    local_experts=E, scratch_rows=S, max_rows=max_rows
                ),
                ceiling_max_rows=max_rows,
                kv_token_share=cut_shares[r] if cut_cells is not None else -1.0,
                kv_stage_cell_bytes=(int(round(cut_shares[r] * float(kv_dcp_cell_bytes)))
                                     if cut_cells is not None else 0),
            )
        )
    return tuple(out)


def describe_rank(fit: DRankResidency) -> str:
    """One log row per rank with ALL terms."""
    ceiling = "KEINE" if fit.ceiling_fraction is None else "%.3f" % fit.ceiling_fraction
    return (
        "rang%d: Ratio %g -> Span %d + Pad %d = E %d, Scratch %d (Staging %d liegt "
        "therein, no own item), f %.3f -> R %d, buffer min(R+S,E) = %s rows x %d layer x "
        "%.3f MiB = %.0f MiB | fest %.0f%s + mamba %.0f + spec %.0f + Aktivierung "
        "%.0f + KV %d Token x %d B%s = %.0f MiB | Budget %.0f -> Rest vor KV %.0f, nach "
        "KV %.0f MiB (%s) -> %s | DECKE f %s (<= %d Zeilen)"
        % (
            fit.rank,
            fit.ratio,
            fit.span,
            fit.pad_rows,
            fit.local_experts,
            fit.scratch_rows,
            fit.staging_rows,
            fit.fraction,
            fit.resident_rows,
            fit.buffer_rows if fit.buffer_rows >= 0 else "KEIN(%s)" % fit.buffer_error,
            fit.n_layers,
            fit.slot_mib,
            fit.expert_mib,
            fit.fixed_mib,
            (
                (" %+.0f Draft-Vokabular" % fit.draft_vocab_delta_mib)
                if fit.draft_vocab_delta_mib
                else ""
            ),
            fit.mamba_mib,
            fit.spec_mib,
            fit.activation_mib,
            fit.kv_tokens,
            fit.kv_cell_bytes,
            (
                (" (Token-Schnitt, Anteil %.3f)" % fit.kv_token_share)
                if fit.kv_token_share >= 0.0
                else ""
            ),
            fit.kv_mib,
            fit.budget_mib,
            fit.pre_kv_rest_mib,
            fit.kv_rest_mib,
            ("%d Token erreichbar" % fit.kv_tokens_reachable()
             if fit.kv_cell_bytes > 0 else "no KV cell on the rank, #239 S0"),
            fit.verdict,
            ceiling,
            fit.ceiling_max_rows,
        )
    )


def refusal_text(fits: Sequence[DRankResidency], *, label: str) -> Optional[str]:
    """The W122 set, if at least one rank does not fit; otherwise ``None``."""
    bad = [f for f in fits if f.refused]
    if not bad:
        return None
    return (
        "%s (%s): the run experts fraction does not fit into the budget on %s "
        "mit %d Token KV -- %s. Die Runtime stirbt daran (KV-Pool-ValueError "
        "'budget leaves no GPU memory for the KV cache', fnFL2x98/x99) bzw. "
        "serves less context than required (fnFL2x100: 117376 tokens). "
        "Largest portable fraction per rank: %s."
        % (
            REFUSAL_CODE,
            label,
            ["rang%d" % f.rank for f in bad],
            bad[0].kv_tokens,
            "; ".join(
                "rang%d f %.3f -> %s, %.0f MiB zuviel"
                % (f.rank, f.fraction, f.verdict, max(0.0, -f.kv_rest_mib))
                for f in bad
            ),
            ",".join(
                "KEINE" if f.ceiling_fraction is None else "%.3f" % f.ceiling_fraction
                for f in fits
            ),
        )
    )


def solve_stage_fraction_by_buffer_rule(
    *,
    budgets_mib: Sequence[float],
    stage_layers: Sequence[int],
    dense_layer_mib: float,
    slot_mib: float,
    num_experts: int,
    scratch_rows: Sequence[float],
    reserve_mib_by_stage: Optional[Sequence[float]] = None,
) -> List[float]:
    """P side, same rule: per PP stage each layer holds ALL experts
    (E = num_experts, no pad), buffer ``min(R + S, E)``. Return: per stage
    the largest fraction; 0.0 means "not even one expert plus scratch"."""
    n = len(stage_layers)
    res = list(reserve_mib_by_stage) if reserve_mib_by_stage is not None else [0.0] * n
    if len(budgets_mib) != n or len(scratch_rows) != n or len(res) != n:
        raise ValueError(
            f"solve_stage_fraction_by_buffer_rule: {n} stages, but {len(budgets_mib)} "
            f"Budgets / {len(scratch_rows)} Scratch / {len(res)} Reserven"
        )
    out: List[float] = []
    for idx, (b, L, s, rsv) in enumerate(zip(budgets_mib, stage_layers, scratch_rows, res)):
        L = max(1, int(L))
        free_mib = float(b) - float(rsv) - L * float(dense_layer_mib)
        # NF-GGUF G5: ``slot_mib`` may be a per-layer vector (mixed-quant GGUF): the stage pays
        # the rows of ITS slice. A plain float is the exact pre-G5 product L x slot.
        if _elr.is_layer_vector(slot_mib):
            layer_rows = _elr.stage_total(slot_mib, stage_layers, idx) if int(stage_layers[idx]) >= 1 else L * float(slot_mib)
        else:
            layer_rows = L * float(slot_mib)
        max_rows = int(math.floor(free_mib / layer_rows)) if slot_mib > 0 else 0
        f = largest_fraction_for_rows(
            local_experts=int(num_experts), scratch_rows=int(s), max_rows=max_rows
        )
        out.append(0.0 if f is None else f)
    return out


# ---------------------------------------------------------------------------
# 4b. the CARD: the item outside the budget (fnFL2 H33)
# ---------------------------------------------------------------------------
#
# The balance above checks the BUDGET. With ``--max-total-tokens 262144`` takes
# the KV pool only 262144 x cell, the rest of the budget stays unused -- and the
# CARD fills what is in no budget item: the free blocks of the
# private pools (graph/tag pools, unreachable for ``empty_cache``) and the
# Transient of the heaviest forward. On the 5090 (D-TP0) the dry run had
# therefore FR_D[0] 0.10/0.15 and SCRATCH_D[0] 86 let through, and x128 died
# with SCRATCH 86 at OOM (H30 R1). Here this item stands MEASURED in the ledger
# (``graph_pool_ledger``): per rank the headroom at the binding measurement point of a
# Reference boats, ``cap - peak - privat_frei``. A boat with other
# buffer shifts it by exactly the buffer bytes (x128 against x141: peak
# +460 MiB at +4 rows x 48 layers = 464 MiB); below that lies the near-OOM-
# limit of the corridor law. No reserve: every term is a measurement.

#: The W code. W123..W125 lie on the layout-switch branch, W126..W128 are
#: assigned on this line (H14, draft-on-P, draft park); W129 stays free
#: for the guards running in parallel.
CARD_REFUSAL_CODE = "W130 PdFlipDCardNearOom"


class DCardReference(msgspec.Struct, frozen=True, kw_only=True):
    """What the card of a D-rank left over at the binding measurement point of a reference boot,
    normalized to an EMPTY expert buffer. Per rank the
    minimum over the boots (conservative, as H8 takes the maximum of the items)."""

    source: str
    model: str
    rank_tp_ratio: str
    #: ``headroom + buffer x layer x row`` of the binding measurement point, MiB.
    headroom0_mib: Tuple[float, ...]
    #: ``card_free + Pufferbytes`` im Decode, MiB (``None`` = kein Decode-Punkt).
    free_decode0_mib: Tuple[Optional[float], ...]
    #: The terms of the binding point, only for printing.
    buffer_rows: Tuple[int, ...]
    cap_mib: Tuple[float, ...]
    peak_mib: Tuple[float, ...]
    private_free_mib: Tuple[float, ...]
    phase: Tuple[str, ...]
    precision_mib: Tuple[float, ...]
    draft_host_rank: int
    draft_vocab_held: bool
    #: H50: did the reference run in H39 state (see DRankReference)?
    dense_repack_outside_pool: bool = False
    #: H64: the verify form of the reference boots (``None`` = recurrent, otherwise
    #: the ring length L of the ReplaySSM spec ring), from the effect in the log.
    replayssm_spec_ring_len: Optional[int] = None
    #: (card credit): the KV that is stuck in the measured headroom --
    #: token of the pool and KV cell per rank ('KV Cache is allocated ...
    #: #tokens', 'KV pool sizing ... cell_size'). 0 / () = unknown: then
    #: a token cut does not shift the card (named, not guessed).
    kv_tokens: int = 0
    kv_cell_bytes: Tuple[int, ...] = ()


def d_card_reference_from_logs(
    boots: Sequence[Tuple[str, str]],
    *,
    n_ranks: int,
    n_layers: int,
    slot_bytes: float,
    model: str,
    rank_tp_ratio: str,
) -> DCardReference:
    """MEASURE the card reference from D logs (``boots`` = (name, text)).

    Per boot and rank: the measurement point with the smallest headroom
    (``graph_pool_ledger.binding_sample``) and the buffer of the same log
    (``MoE expert-offload active on layer 47``). If either of the two is
    missing for a rank in ALL boots, it is refused instead of inserting a
    zero -- a missing private term is the whole item.
    """
    from flliper.srt.planner import graph_pool_ledger as gpl

    layer_mib = float(n_layers) * float(slot_bytes) / MIB
    h39 = _boots_dense_repack_state(boots)
    ring = _boots_replayssm_spec_state(boots)
    best: Dict[int, Tuple[float, object, int]] = {}
    dec: Dict[int, float] = {}
    host = -1
    vocab_held = False
    kv_geoms = set()
    for _name, text in boots:
        obs = _observe_boot(text, n_layers=n_layers)
        toks = {int(v) for v in obs["kv_tokens"].values()}
        kv_geoms.add((
            toks.pop() if len(toks) == 1 else 0,
            tuple(int(obs["cell"].get(r, 0)) for r in range(n_ranks)),
        ))
        samples = gpl.samples_from_log(text)
        for r, ss in samples.items():
            if r not in obs["buffer"]:
                continue
            rows = int(obs["buffer"][r])
            s = gpl.binding_sample(ss)
            if s is None:
                continue
            h0 = s.headroom_mib + rows * layer_mib
            if r not in best or h0 < best[r][0]:
                best[r] = (h0, s, rows)
            d = gpl.decode_sample(ss)
            if d is not None:
                f0 = d.card_free_mib + rows * layer_mib
                dec[r] = min(dec.get(r, f0), f0)
        for r, has in obs["draft_experts"].items():
            if has:
                host = r
                vocab_held = vocab_held or bool(obs["draft_vocab"].get(r, 0.0))
    missing = [r for r in range(n_ranks) if r not in best]
    if missing:
        raise ValueError(
            "D-cards-reference incomplete in %s: rank %s without measured "
            "private term (PDFLIP-GRAPH-POOL or [vram-peak] + #1027) or without "
            "Pufferzeile" % ([b[0] for b in boots], missing)
        )
    return DCardReference(
        source=" + ".join(b[0] for b in boots),
        model=model,
        rank_tp_ratio=rank_tp_ratio,
        headroom0_mib=tuple(round(best[r][0], 1) for r in range(n_ranks)),
        free_decode0_mib=tuple(
            (round(dec[r], 1) if r in dec else None) for r in range(n_ranks)
        ),
        buffer_rows=tuple(best[r][2] for r in range(n_ranks)),
        cap_mib=tuple(round(best[r][1].cap_mib, 1) for r in range(n_ranks)),
        peak_mib=tuple(round(best[r][1].peak_mib, 1) for r in range(n_ranks)),
        private_free_mib=tuple(
            round(best[r][1].private_free_mib, 1) for r in range(n_ranks)
        ),
        phase=tuple(best[r][1].phase for r in range(n_ranks)),
        precision_mib=tuple(
            round(best[r][1].precision_mib, 1) for r in range(n_ranks)
        ),
        draft_host_rank=host,
        draft_vocab_held=vocab_held,
        dense_repack_outside_pool=h39,
        replayssm_spec_ring_len=ring,
        # one KV geometry in every boot (and on every rank's pool), else unknown
        **_card_kv_geometry(kv_geoms),
    )


def _card_kv_geometry(geoms) -> Dict[str, object]:
    """the KV geometry of the card reference, if all boots built the
    same (token > 0, each cell > 0); otherwise unknown (empty)."""
    if len(geoms) != 1:
        return {}
    tokens, cells = next(iter(geoms))
    if int(tokens) <= 0 or not cells or any(int(c) <= 0 for c in cells):
        return {}
    return {"kv_tokens": int(tokens), "kv_cell_bytes": tuple(int(c) for c in cells)}


#: The measured card reference of the Next-Flash-Form-A-D group, derived
#: from :func:`d_card_reference_from_logs` out of fnFL2x141 (c9ea5d5d24) and
#: fnFL2x144 (cc660d8786), both FR_D 0.06,0.44,0.365 / SCRATCH_D 82,48,48,
#: FR_P 0.26,0.45,0.39 ($FLLIPER_RIG_ROOT/evidence-665-f1/boot_weg2_fnFL2x14{1,4}_*.D.log;
#: the same rows lie as fixture under
#: test/registered/unit/pdflip/fixtures/d_card_h33/). Binding is on each rank
#: the ``[vram-peak] decode`` point; TP0 from x144 (608 MiB headroom, x141 618).
#: The test ``test_the_shipped_card_reference_is_the_logs_own_measurement``
#: binds them to the logs. Refresh: ``--d-card-reference-logs``.
D_CARD_REFERENCE_FNFL2 = DCardReference(
    source="fnFL2x141 + fnFL2x144",
    model="Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist",
    rank_tp_ratio="1,0,0",
    headroom0_mib=(11513.8, 16705.9, 16661.4),
    free_decode0_mib=(11970.6, 17417.7, 17339.1),
    buffer_rows=(94, 112, 113),
    cap_mib=(29388.8, 18780.2, 18780.2),
    peak_mib=(23787.5, 14428.2, 14438.4),
    private_free_mib=(4993.1, 640.1, 790.3),
    phase=("decode", "decode", "decode"),
    precision_mib=(15.4, 15.4, 15.4),
    draft_host_rank=0,
    draft_vocab_held=False,
    dense_repack_outside_pool=False,
    # x141/x144 'KV Cache is allocated ... #tokens: 262144' and
    # 'cell_size=14143/768/768' on TP0/TP1/TP2
    kv_tokens=262144,
    kv_cell_bytes=(14143, 768, 768),
)

#: fnFL2 H50: the card reference in the H39 state, from
#: :func:`d_card_reference_from_logs` from fnFL2x151 + fnFL2x158 (fixture
#: ``d_h39_h50``). Binding on every rank is ``PDFLIP-GRAPH-POOL phase=decode``;
#: D-TP0 from x158: cap 29369 - peak 23800 - privat_frei 625 = 4944 MiB
#: Head room at 94 rows (x151 4969; x150 before H39: privat_frei 4993,
#: head room 618). The 4368 MiB less privat_frei are the dead blocks,
#: took the H39 from the tag pools (pool 0.2 'weights' 2494 -> 1258).
#: Decode-free (finding, no stopper) is the minimum: x151 held in decode
#: 3485 MiB general allocator cache (card_free 2429), x158 488 (5399).
D_CARD_REFERENCE_FNFL2_H39 = DCardReference(
    source="fnFL2x151 + fnFL2x158",
    model="Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist",
    rank_tp_ratio="1,0,0",
    headroom0_mib=(15849.7, 16701.2, 16873.4),
    free_decode0_mib=(13334.7, 16114.2, 15926.4),
    buffer_rows=(94, 122, 133),
    cap_mib=(29369.0, 18782.0, 18802.0),
    peak_mib=(23800.0, 15551.0, 16788.0),
    private_free_mib=(625.0, 684.0, 571.0),
    phase=("decode", "decode", "decode"),
    precision_mib=(3.0, 3.0, 3.0),
    draft_host_rank=0,
    draft_vocab_held=False,
    dense_repack_outside_pool=True,
    # x151/x158 'KV Cache is allocated ... #tokens: 262144' and
    # 'cell_size=14143/768/768' on TP0/TP1/TP2
    kv_tokens=262144,
    kv_cell_bytes=(14143, 768, 768),
)

#: The built-in references per tree state (H50): chosen according to
#: FLLIPER_PDFLIP_DENSE_REPACK_OUTSIDE_POOL of the D group, never after "newest".
D_RESIDENCY_REFERENCES: Tuple[DRankReference, ...] = (
    D_RESIDENCY_REFERENCE_FNFL2,
    D_RESIDENCY_REFERENCE_FNFL2_H39,
)
D_CARD_REFERENCES: Tuple[DCardReference, ...] = (
    D_CARD_REFERENCE_FNFL2,
    D_CARD_REFERENCE_FNFL2_H39,
)


def h39_state_text(state: bool) -> str:
    return (
        "H39 on: dense repack outside the tag pools"
        if state
        else "H39 off: checkpoint tensors and repack into the day pools"
    )


class DCardFit(msgspec.Struct, frozen=True, kw_only=True):
    """A D-rank on its CARD: headroom after the heaviest forward and
    decode-free, both shifted from the reference by the buffer bytes."""

    rank: int
    fraction: float
    scratch_rows: int
    local_experts: int
    buffer_rows: int
    ref_buffer_rows: int
    layer_row_mib: float
    expert_delta_mib: float
    vocab_delta_mib: float
    headroom_mib: float
    free_decode_mib: Optional[float]
    near_oom_mib: float
    band_floor_mib: float
    ceiling_fraction: Optional[float]
    ceiling_max_rows: int

    @property
    def verdict(self) -> str:
        if self.buffer_rows < 0:
            return "KEIN PUFFER (W122)"
        if self.headroom_mib < self.near_oom_mib:
            return "STIRBT AN DER KARTE"
        if self.free_decode_mib is not None and self.free_decode_mib < self.band_floor_mib:
            return "PASST, KORRIDOR GERISSEN (finding, not a stopper)"
        return "PASST"

    @property
    def refused(self) -> bool:
        return self.verdict == "STIRBT AN DER KARTE"


def solve_d_card(
    *,
    fits: Sequence[DRankResidency],
    reference: DCardReference,
    vocab_mib: float,
    share_embed: bool,
    near_oom_mib: float,
    band_floor_mib: float,
) -> Tuple[DCardFit, ...]:
    """Per D rank the card balance::

        headroom_r = headroom0_r - L x slot x buffer_rows_r - vocab_delta_r
                     >= near_oom        (corridor_guard.NEAR_OOM_MIB)

    ``vocab_delta_r`` holds on the draft host: ``+vocab`` if this boot
    holds its own draft table and the reference does not, ``-vocab`` in the
    reverse case. ``free_decode`` is the card in decode (finding against
    the band floor, not a stopper).
    """
    n = len(fits)
    if len(reference.headroom0_mib) != n:
        raise ValueError(
            f"solve_d_card: {n} ranks, but the cards-reference "
            f"({reference.source}) hat {len(reference.headroom0_mib)}"
        )
    out: List[DCardFit] = []
    for fit in fits:
        r = fit.rank
        layer_mib = float(fit.n_layers) * float(fit.slot_mib)
        delta = 0.0
        if r == reference.draft_host_rank:
            holds = not share_embed
            if holds and not reference.draft_vocab_held:
                delta = float(vocab_mib)
            elif not holds and reference.draft_vocab_held:
                delta = -float(vocab_mib)
        rows = int(fit.buffer_rows)
        expert = max(rows, 0) * layer_mib
        head = float(reference.headroom0_mib[r]) - expert - delta
        f0 = reference.free_decode0_mib[r]
        free_dec = None if f0 is None else float(f0) - expert - delta
        max_rows = int(
            math.floor(
                (float(reference.headroom0_mib[r]) - delta - float(near_oom_mib))
                / layer_mib
            )
        )
        out.append(
            DCardFit(
                rank=r,
                fraction=float(fit.fraction),
                scratch_rows=int(fit.scratch_rows),
                local_experts=int(fit.local_experts),
                buffer_rows=rows,
                ref_buffer_rows=int(reference.buffer_rows[r]),
                layer_row_mib=layer_mib,
                expert_delta_mib=(rows - int(reference.buffer_rows[r])) * layer_mib,
                vocab_delta_mib=delta,
                headroom_mib=head,
                free_decode_mib=free_dec,
                near_oom_mib=float(near_oom_mib),
                band_floor_mib=float(band_floor_mib),
                ceiling_fraction=largest_fraction_for_rows(
                    local_experts=int(fit.local_experts),
                    scratch_rows=int(fit.scratch_rows),
                    max_rows=max_rows,
                ),
                ceiling_max_rows=max_rows,
            )
        )
    return tuple(out)


def describe_card(card: DCardFit, reference: DCardReference) -> str:
    r = card.rank
    edge = scratch_edge(
        local_experts=card.local_experts,
        fraction=card.fraction,
        max_rows=card.ceiling_max_rows,
    )
    ceiling = "KEINE" if card.ceiling_fraction is None else "%.3f" % card.ceiling_fraction
    free_dec = "n/a" if card.free_decode_mib is None else "%.0f" % card.free_decode_mib
    return (
        "rang%d: Referenz %d Zeilen, Kopfraum %.0f = cap %.0f - peak %.0f - "
        "privat_frei %.0f MiB at point '%s' (+-%.0f); here f %.3f S %d -> %s "
        "Zeilen, Puffer %+.0f MiB%s -> Kopfraum %.0f MiB (near-OOM %.0f), Decode "
        "free %s MiB (band floor %.0f) -> %s | KARTEN-DECKE f %s (<= %d rows) | "
        "KARTEN-KANTE bei f %.3f: <= %d Zeilen = SCRATCH <= %s"
        % (
            r,
            reference.buffer_rows[r],
            reference.headroom0_mib[r] - reference.buffer_rows[r] * card.layer_row_mib,
            reference.cap_mib[r],
            reference.peak_mib[r],
            reference.private_free_mib[r],
            reference.phase[r],
            reference.precision_mib[r],
            card.fraction,
            card.scratch_rows,
            card.buffer_rows if card.buffer_rows >= 0 else "KEIN",
            card.expert_delta_mib,
            (" %+.0f Draft-Vokabular" % card.vocab_delta_mib)
            if card.vocab_delta_mib
            else "",
            card.headroom_mib,
            card.near_oom_mib,
            free_dec,
            card.band_floor_mib,
            card.verdict,
            ceiling,
            card.ceiling_max_rows,
            card.fraction,
            edge[0],
            "KEINE" if edge[1] is None else edge[1],
        )
    )


class DCardLedger(msgspec.Struct, frozen=True, kw_only=True):
    """rc12c (NF long run, 27.09.): the CARD of a D-rank from the SAME
    terms the launcher draws its budget from (``budgets_from_dc``),
    instead of from a reference boot of an old form.

    The H33 card computed against fnFL2x151/x158 (headroom 4944 MiB at 94
    rows), the budget balance against their fixed item 7264 MiB -- two
    sides of a seam, and they contradicted each other: rc12c printed "Rest nach KV
    1202 -> PASST" next to "Decode frei -1096 -> KORRIDOR GERISSEN (finding, no
    stopper)", and D TP0 died at the edge. Here the card is the balance
    ``total - carve - schlafend - wach - Posten >= Floor`` with ``wach`` =
    measured rest against the booked form (``D_AWAKE_REST_MIB``,
    pdflip/d_awake_rest.py) or, where it is not measured, what the
    budget deducts above the floor (404 + overshoot). Budget and card
    thus say the same thing by construction -- tested, not assumed."""

    source: str
    total_mib: Tuple[float, ...]
    carve_mib: Tuple[float, ...]
    #: dormant_other + served_dormant_growth of the other group
    dormant_mib: Tuple[float, ...]
    floor_mib: Tuple[float, ...]
    awake_mib: Tuple[float, ...]
    awake_source: Tuple[str, ...]
    #: what the launcher's measured corridor pass took off the formula on top
    #: (``corridor_budget.solve_corridor_budgets`` may only lower a budget)
    corridor_pass_mib: Tuple[float, ...] = ()

    def card_budget_mib(self, r: int) -> float:
        """What the card lets the item of rank ``r`` have, in the 8-MiB
        granularity of ``budgets_from_dc`` (otherwise both sides argued about
        less than 8 MiB)."""
        b = (
            float(self.total_mib[r])
            - float(self.floor_mib[r])
            - float(self.dormant_mib[r])
            - float(self.carve_mib[r])
            - float(self.awake_mib[r])
        )
        b = float((int(b) // 8) * 8)
        if r < len(self.corridor_pass_mib):
            b -= float(self.corridor_pass_mib[r])
        return b


def solve_d_card_ledger(
    *, fits: Sequence[DRankResidency], ledger: DCardLedger
) -> Tuple[DCardFit, ...]:
    """Per D rank the card from the ledger: free at worst-case peak =
    ``Floor + Kartenbudget - Posten`` (items = the same ones that the budget
    balance computes, incl. activation and 262k-KV), measured against the floor.
    ``near_oom`` and ``band_floor`` are here both the floor: below it
    the budget side refuses (262K VERFEHLT), hence also the card."""
    n = len(fits)
    if len(ledger.total_mib) != n:
        raise ValueError(
            f"solve_d_card_ledger: {n} ranks, but the ledger ({ledger.source}) "
            f"hat {len(ledger.total_mib)}"
        )
    out: List[DCardFit] = []
    for fit in fits:
        r = fit.rank
        layer_mib = float(fit.n_layers) * float(fit.slot_mib)
        posts = float(fit.budget_mib) - float(fit.kv_rest_mib)
        non_buffer = posts - float(fit.expert_mib)
        card_budget = ledger.card_budget_mib(r)
        floor = float(ledger.floor_mib[r])
        max_rows = int(math.floor((card_budget - non_buffer) / layer_mib))
        out.append(
            DCardFit(
                rank=r,
                fraction=float(fit.fraction),
                scratch_rows=int(fit.scratch_rows),
                local_experts=int(fit.local_experts),
                buffer_rows=int(fit.buffer_rows),
                ref_buffer_rows=int(fit.buffer_rows),
                layer_row_mib=layer_mib,
                expert_delta_mib=0.0,
                vocab_delta_mib=float(fit.draft_vocab_delta_mib),
                headroom_mib=floor + card_budget - posts,
                free_decode_mib=None,
                near_oom_mib=floor,
                band_floor_mib=floor,
                ceiling_fraction=largest_fraction_for_rows(
                    local_experts=int(fit.local_experts),
                    scratch_rows=int(fit.scratch_rows),
                    max_rows=max_rows,
                ),
                ceiling_max_rows=max_rows,
            )
        )
    return tuple(out)


def describe_card_ledger(card: DCardFit, fit: DRankResidency, ledger: DCardLedger) -> str:
    r = card.rank
    edge = scratch_edge(
        local_experts=card.local_experts,
        fraction=card.fraction,
        max_rows=card.ceiling_max_rows,
    )
    posts = float(fit.budget_mib) - float(fit.kv_rest_mib)
    return (
        "rang%d: total %.0f - carve %.0f - sleeping %.0f - awake %.0f (%s) - items "
        "%.0f (buffer %s rows %.0f + fixed %.0f + mamba %.0f + spec %.0f + activation "
        "%.0f + KV %.0f) = frei %.0f MiB am Worst-Case-Peak (Floor %.0f) -> %s | "
        "KANTE bei f %.3f: <= %d Zeilen = SCRATCH <= %s"
        % (
            r,
            ledger.total_mib[r],
            ledger.carve_mib[r],
            ledger.dormant_mib[r],
            ledger.awake_mib[r],
            ledger.awake_source[r],
            posts,
            card.buffer_rows if card.buffer_rows >= 0 else "KEIN",
            fit.expert_mib,
            fit.fixed_mib + fit.draft_vocab_delta_mib,
            fit.mamba_mib,
            fit.spec_mib,
            fit.activation_mib,
            fit.kv_mib,
            card.headroom_mib,
            card.near_oom_mib,
            "PASST" if card.headroom_mib >= card.near_oom_mib else "STIRBT AN DER KARTE",
            card.fraction,
            edge[0],
            "KEINE" if edge[1] is None else edge[1],
        )
    )


def card_refusal_text(
    cards: Sequence[DCardFit], reference: DCardReference, *, label: str
) -> Optional[str]:
    """The W130 sentence, when at least one rank dies on its card."""
    bad = [c for c in cards if c.refused]
    if not bad:
        return None
    return (
        "%s (%s): the expert buffer fits in the budget, but not on the card "
        "of %s -- %s. The item outside the budget (free blocks of private "
        "Graph-/Tag-Pools, fuer empty_cache unerreichbar, plus die Transiente des "
        "heaviest forwards) is measured in %s; fnFL2x128 (SCRATCH_D 82->86 at "
        "the 5090) died from exactly that (OOM in Extend, 74.81 MiB free, 4.75 GiB in "
        "private pools). Largest portable fraction per rank on the card: %s."
        % (
            CARD_REFUSAL_CODE,
            label,
            ["rang%d" % c.rank for c in bad],
            "; ".join(
                "rang%d f %.3f S %d -> %d Zeilen, Kopfraum %.0f MiB < near-OOM %.0f"
                % (
                    c.rank,
                    c.fraction,
                    c.scratch_rows,
                    c.buffer_rows,
                    c.headroom_mib,
                    c.near_oom_mib,
                )
                for c in bad
            ),
            reference.source,
            ",".join(
                "KEINE" if c.ceiling_fraction is None else "%.3f" % c.ceiling_fraction
                for c in cards
            ),
        )
    )


# ---------------------------------------------------------------------------
# 5. the launcher seam: everything that the D-FRACTION-SOLVE reads, in ONE place
# ---------------------------------------------------------------------------


class DResidencyPlan(msgspec.Struct, frozen=True, kw_only=True):
    """What the launcher prints (``lines``) and whether it refuses (``refusal``,
    the W122 sentence and/or the W130 sentence; ``None`` = the boot fits or the
    computation is dropped)."""

    lines: Tuple[str, ...]
    refusal: Optional[str]
    fits: Tuple[DRankResidency, ...] = ()
    #: H33: the card balance per rank (empty = it did not apply, reason in ``lines``).
    card_fits: Tuple["DCardFit", ...] = ()
    #: rc12e: the overflow waves derived from the solved form
    #: (``derive_waves``); ``None`` = not derived, the env applies.
    overflow_waves: Optional[int] = None
    #: S2b: FR_D, which the planner sets with the token cut (empty =
    #: the run FR applies); the launcher writes it into the D-arguments.
    solved_fractions: Tuple[float, ...] = ()
    #: the resolved token cut in 64ths (empty = no cut/given).
    kv_token_cut: Tuple[int, ...] = ()
    #: S3f: the ownership vector (``--rank-moe-ratio``) that the planner
    #: sets below ``owned`` (empty = the given one applies).
    solved_owner_ratio: Tuple[int, ...] = ()
    #: S3f: before/after for the record (empty = no owned-solve).
    owner_record: Tuple[Tuple[str, object], ...] = ()
    #: 01.10. (y6n): Scratch rows per rank, that hold the resolved form for the
    #: wave floor needs over the given scratch (empty = none); the
    #: Launcher raises FLLIPER_MOE_SCRATCH_SLOTS and resolves anew (#251c-Weg)
    owned_scratch_raise: Tuple[int, ...] = ()


# ---------------------------------------------------------------------------
# 6. (H64) the verify form of the D group: recurrent or ReplaySSM-Spec-Ring
# ---------------------------------------------------------------------------

#: H64: the row that a D rank matches against the ReplaySSM spec ring when building the
#: prints the mamba pools once (``MambaPool``, 27B ReplaySSM S2). As with H39,
#: the form of a reference log the EFFECT, never a flag of the argument row.
REPLAYSSM_SPEC_RING_MARK = "GDN ReplaySSM SPEC ring allocated"
_RX_SPEC_RING = re.compile(re.escape(REPLAYSSM_SPEC_RING_MARK) + r" \(L=(\d+),")

#: dtype names of the configuration/argument line -> bytes per element.
_DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2}


def boot_replayssm_spec_ring_len(text: str) -> Optional[int]:
    """The ring length L of a D-log with spec ring, ``None`` = recurrent
    verify (per-draft intermediate states)."""
    m = _RX_SPEC_RING.search(text)
    return int(m.group(1)) if m else None


def _boots_replayssm_spec_state(boots: Sequence[Tuple[str, str]]) -> Optional[int]:
    """The verify form of ONE reference. Mixing both forms (or two
    ring lengths) would mean taking the maximum of two allocations
    that differ by ~0,4 GiB on D-TP0 of the Next-Flash form -- that
    is refused, not averaged (like H39)."""
    states = {name: boot_replayssm_spec_ring_len(text) for name, text in boots}
    if len(set(states.values())) > 1:
        raise ValueError(
            "Reference mixes D-boats of different Verify-form ('%s', L): %s"
            % (REPLAYSSM_SPEC_RING_MARK, states)
        )
    return next(iter(states.values()), None)


def spec_form_text(ring_len: Optional[int]) -> str:
    return (
        "recurrent Verify (intermediate state per draft step)"
        if ring_len is None
        else "ReplaySSM-Spec-Ring L=%d" % int(ring_len)
    )


class ReplaySSMSpecForm(msgspec.Struct, frozen=True, kw_only=True):
    """H64: determines the item 'speculative
    intermediate state' and the verify allocation at the verify form of the D group;
    built by the
    launcher (``d_replayssm_spec_plan_form``), only under --d-replayssm-spec on.
    """

    #: --linear-replayssm-cache-len below --enable-linear-replayssm-spec;
    #: ``None`` = recurrent verify.
    ring_len: Optional[int]
    #: The widest verify window D (NEXTN: --speculative-num-draft-tokens,
    #: as D runs it; DFLASH: the block).
    draft_tokens: int
    #: D's --max-running-requests. The item counts that many rows
    #: (``capped_reqs``), the allocation one more padding row
    #: (``spec_state_size + 1``).
    max_running: int
    #: D's --mamba-ssm-dtype; ``None`` = that of the checkpoint.
    ssm_dtype: Optional[str] = None


class GdnSpecUnitBytes(msgspec.Struct, frozen=True, kw_only=True):
    """Bytes per GDN unit (1 k-head + r v-heads), layer and request row:
    the runtime formulas from ``configs/mamba_utils.py`` (``mamba_cache_per_req``,
    ``spec_ring_workspace_bytes_per_req``, ``replayssm_ring_bytes_per_req``) per
    unit, bound to them per test. Everything scales linearly with the units
    of a rank (uneven GDN-TP divides in whole units), therefore the
    ratios below are rank- and layer-free."""

    per_req: float
    #: ONE SSM state (= a per-draft intermediate state of the recurrent verify).
    ssm: float
    #: The conv verify windows; they remain allocated in BOTH forms.
    conv_window: float
    #: The ring of length L (d, k, their low parts at 16 bits, g in fp32);
    #: 0 for the recurrent verify.
    ring: float


def gdn_spec_unit_bytes(
    text_cfg: Mapping[str, object],
    *,
    draft_tokens: int,
    ring_len: Optional[int],
    ssm_dtype: Optional[str] = None,
    act_dtype: Optional[str] = None,
) -> GdnSpecUnitBytes:
    """The unit bytes from the checkpoint geometry (``text_config``).

    Activation dtype (conv state, ring records) = the model dtype as in
    ``mamba2_state_dtype`` (without FLLIPER_MAMBA_CONV_DTYPE); SSM dtype = D's
    --mamba-ssm-dtype, otherwise that of the checkpoint, otherwise float32.
    """
    k = int(text_cfg["linear_key_head_dim"])
    v = int(text_cfg["linear_value_head_dim"])
    hv = int(text_cfg["linear_num_value_heads"])
    h = int(text_cfg["linear_num_key_heads"])
    if h <= 0 or hv % h:
        raise ValueError(
            "GDN geometry: %d v-heads are not a multiple of %d k-heads" % (hv, h)
        )
    r = hv // h
    kc = int(text_cfg["linear_conv_kernel_dim"])
    act_name = str(
        act_dtype or text_cfg.get("dtype") or text_cfg.get("torch_dtype") or "bfloat16"
    )
    ssm_name = str(ssm_dtype or text_cfg.get("mamba_ssm_dtype") or "float32")
    act = _DTYPE_BYTES[act_name]
    ssm_b = _DTYPE_BYTES[ssm_name]
    conv_dim = 2 * k + r * v
    ssm = float(r * v * k * ssm_b)
    ring = 0.0
    if ring_len is not None:
        L = int(ring_len)
        ring = float(r * L * v * act + L * k * act + r * L * 4)
        if act != 4:
            ring += float(r * L * v * act + L * k * act)
    return GdnSpecUnitBytes(
        per_req=float(conv_dim * (kc - 1) * act) + ssm,
        ssm=ssm,
        conv_window=float(conv_dim * (int(draft_tokens) + kc - 2) * act),
        ring=ring,
    )


def _spec_post_and_alloc(
    per_req_mib: float,
    *,
    ring_len: Optional[int],
    form: ReplaySSMSpecForm,
    unit_of,
) -> Tuple[float, float]:
    """(items, verify allocation without conv window) of a rank in MiB, for
    the form ``ring_len``: the item as ``handle_max_mamba_cache`` books it
    (``per_req x capped x D`` or ``capped x Ring-Werkraum``), the allocation
    as ``MambaPool`` builds it (``spec_state_size + 1`` rows)."""
    u = unit_of(ring_len)
    cap = int(form.max_running)
    rows = cap + 1
    d = int(form.draft_tokens)
    if ring_len is None:
        return (
            per_req_mib * cap * d,
            per_req_mib * rows * d * u.ssm / u.per_req,
        )
    return (
        per_req_mib * cap * (u.conv_window + u.ring) / u.per_req,
        per_req_mib * rows * u.ring / u.per_req,
    )


class ReplaySSMSpecRebook(msgspec.Struct, frozen=True, kw_only=True):
    """H64: per rank the measured item of the reference and what the run
    form books (budget) or allocates (card), MiB -- COMPUTED from the
    measured reference item, not measured."""

    ref_ring_len: Optional[int]
    ring_len: Optional[int]
    per_req_mib: Tuple[float, ...]
    spec_ref_mib: Tuple[float, ...]
    spec_mib: Tuple[float, ...]
    alloc_ref_mib: Tuple[float, ...]
    alloc_mib: Tuple[float, ...]

    @property
    def freed_mib(self) -> Tuple[float, ...]:
        """What the card gains per rank relative to the reference form (MiB)."""
        return tuple(
            round(a - b, 1) for a, b in zip(self.alloc_ref_mib, self.alloc_mib)
        )


def replayssm_spec_rebook(
    *,
    spec_mib_ref: Sequence[float],
    ref_ring_len: Optional[int],
    form: ReplaySSMSpecForm,
    text_cfg: Mapping[str, object],
    act_dtype: Optional[str] = None,
) -> ReplaySSMSpecRebook:
    """Rebook the spec item of a reference onto the run Verify form.

    The measured item carries per rank ``per_req x capped x D`` (recurrent)
    or ``capped x Ring-Werkraum`` (Ring) -- from this follows the state per
    request ``per_req`` of the rank (0 on a rank without GDN heads, Form-A
    worker), and from it both forms. Assumed, as for any other
    reference item: the same D form (window, --max-running-requests,
    SSM dtype) as the boot that the reference represents.
    """

    def unit_of(ring_len):
        return gdn_spec_unit_bytes(
            text_cfg,
            draft_tokens=form.draft_tokens,
            ring_len=ring_len,
            ssm_dtype=form.ssm_dtype,
            act_dtype=act_dtype,
        )

    cap = int(form.max_running)
    d = int(form.draft_tokens)
    if cap <= 0 or d <= 0:
        raise ValueError(
            "ReplaySSMSpecForm: --max-running-requests %d, window %d" % (cap, d)
        )
    per_req: List[float] = []
    for s in spec_mib_ref:
        if ref_ring_len is None:
            per_req.append(float(s) / (cap * d))
        else:
            u = unit_of(ref_ring_len)
            per_req.append(float(s) / cap * u.per_req / (u.conv_window + u.ring))
    ref = [
        _spec_post_and_alloc(p, ring_len=ref_ring_len, form=form, unit_of=unit_of)
        for p in per_req
    ]
    run = [
        _spec_post_and_alloc(p, ring_len=form.ring_len, form=form, unit_of=unit_of)
        for p in per_req
    ]
    return ReplaySSMSpecRebook(
        ref_ring_len=ref_ring_len,
        ring_len=form.ring_len,
        per_req_mib=tuple(per_req),
        spec_ref_mib=tuple(float(s) for s in spec_mib_ref),
        spec_mib=tuple(round(r[0], 1) for r in run),
        alloc_ref_mib=tuple(round(r[1], 1) for r in ref),
        alloc_mib=tuple(round(r[1], 1) for r in run),
    )


def replayssm_spec_alloc_mib(
    *,
    per_req_mib: Sequence[float],
    ring_len: Optional[int],
    form: ReplaySSMSpecForm,
    text_cfg: Mapping[str, object],
    act_dtype: Optional[str] = None,
) -> Tuple[float, ...]:
    """H64: the verify allocation without conv window per rank (MiB) in the form
    ``ring_len`` -- for the card, whose reference may have a different form
    than the budget reference."""

    def unit_of(rl):
        return gdn_spec_unit_bytes(
            text_cfg,
            draft_tokens=form.draft_tokens,
            ring_len=rl,
            ssm_dtype=form.ssm_dtype,
            act_dtype=act_dtype,
        )

    return tuple(
        round(
            _spec_post_and_alloc(
                float(p), ring_len=ring_len, form=form, unit_of=unit_of
            )[1],
            1,
        )
        for p in per_req_mib
    )


def describe_spec_rebook(
    rb: ReplaySSMSpecRebook, *, source: str, form: ReplaySSMSpecForm
) -> str:
    return (
        "REPLAYSSM-SPEC (H64): D runs with %s (window %d, --max-running-requests "
        "%d, SSM %s), the reference %s is measured with %s -> 'speculative "
        "intermediate state' per rank [%s] MiB (budget), verify allocation without "
        "Conv-Fenster [%s] MiB (Karte, Kopfraum %s MiB) -- GERECHNET aus dem "
        "measured reference items (per_req at rank %s MiB), not measured"
        % (
            spec_form_text(rb.ring_len),
            int(form.draft_tokens),
            int(form.max_running),
            form.ssm_dtype or "des Checkpoints",
            source,
            spec_form_text(rb.ref_ring_len),
            ", ".join(
                "%.1f -> %.1f" % (a, b) for a, b in zip(rb.spec_ref_mib, rb.spec_mib)
            ),
            ", ".join(
                "%.1f -> %.1f" % (a, b) for a, b in zip(rb.alloc_ref_mib, rb.alloc_mib)
            ),
            ["%+.1f" % x for x in rb.freed_mib],
            ["%.2f" % p for p in rb.per_req_mib],
        )
    )


# ---------------------------------------------------------------------------
# 7. (H91b, H95) the seats of the D-group: n = 1..--d-bs per flip (handoff_n)
# ---------------------------------------------------------------------------


class SeatRebook(msgspec.Struct, frozen=True, kw_only=True):
    """H91b: the seat-proportional items of a reference, rebooked onto the
    seat count of the boot -- COMPUTED from the measured items, not measured.
    H95: the same rebooking for every n = 1..--d-bs (:func:`seat_table`);
    bs2 is only n = 2.

    ``mamba``: the runtime builds ``ceil(Sitze x ratio x 1.25)`` state slots
    (``_auto_mamba_demand_size``), the slot costs ``mamba_ref / slots_ref``.
    ``spec``: 'speculative intermediate state' is ``per_req x Sitze x D``
    (recurrent) resp. ``Sitze x Ring-Werkraum`` -- in both forms linear in
    the seats."""

    ref_seats: int
    seats: int
    slots_ref: int
    slots: int
    mamba_ref_mib: Tuple[float, ...]
    mamba_mib: Tuple[float, ...]
    spec_ref_mib: Tuple[float, ...]
    spec_mib: Tuple[float, ...]

    @property
    def budget_delta_mib(self) -> Tuple[float, ...]:
        return tuple(
            round((m - m0) + (s - s0), 1)
            for m, m0, s, s0 in zip(
                self.mamba_mib, self.mamba_ref_mib, self.spec_mib, self.spec_ref_mib
            )
        )


def seat_rebook(reference: DRankReference, *, seats: int) -> SeatRebook:
    from flliper.srt.pdflip.d_seats import mamba_slots_for_seats

    ref_seats = max(1, int(reference.max_running))
    s = max(1, int(seats))
    slots_ref = mamba_slots_for_seats(ref_seats)
    slots = mamba_slots_for_seats(s)
    return SeatRebook(
        ref_seats=ref_seats,
        seats=s,
        slots_ref=slots_ref,
        slots=slots,
        mamba_ref_mib=tuple(float(m) for m in reference.mamba_mib),
        mamba_mib=tuple(round(float(m) / slots_ref * slots, 1) for m in reference.mamba_mib),
        spec_ref_mib=tuple(float(x) for x in reference.spec_mib),
        spec_mib=tuple(round(float(x) / ref_seats * s, 1) for x in reference.spec_mib),
    )


def describe_seat_rebook(rb: SeatRebook, *, source: str) -> str:
    return (
        "D-SITZE (H91b): D drives %d seat(s), the reference %s is measured with %d -> "
        "'mamba state pool' %d -> %d Slots, je Rang [%s] MiB; 'speculative intermediate "
        "state' per rank [%s] MiB; budget delta per rank %s MiB -- COMPUTED from the "
        "measured items (slot formula ceil(seats x 5 x 1.25), spec linear in the "
        "Sitzen), nicht gemessen"
        % (
            rb.seats,
            source,
            rb.ref_seats,
            rb.slots_ref,
            rb.slots,
            ", ".join("%.1f -> %.1f" % (a, b) for a, b in zip(rb.mamba_ref_mib, rb.mamba_mib)),
            ", ".join("%.1f -> %.1f" % (a, b) for a, b in zip(rb.spec_ref_mib, rb.spec_mib)),
            ["%+.1f" % d for d in rb.budget_delta_mib],
        )
    )


#: The D group's MoE graph mode; the per-step row bound below holds only for
#: the device-planned pool (``expert_offload.prepare_pool``).
POOL_GRAPH_MODE_ENV = "FLLIPER_MOE_OFFLOAD_GRAPH_MODE"

#: H95: FLLIPER_OPT_MOE_POOL_OVERFLOW_WAVES (environ.py, EnvInt default 0) --
#: mirrored like DRAFT_SHARE_EMBED because the launcher reads GROUP D's env.
POOL_OVERFLOW_WAVES_ENV = "FLLIPER_OPT_MOE_POOL_OVERFLOW_WAVES"


def pool_overflow_waves(env: Mapping[str, str]) -> int:
    """H95: the wave cap group D runs with; 1 when off (0, 1 or unset)."""
    raw = str(env.get(POOL_OVERFLOW_WAVES_ENV, "")).strip()
    if not raw:
        return 1
    try:
        n = int(raw)
    except ValueError as exc:
        raise ValueError('%s="%s" is not a number' % (POOL_OVERFLOW_WAVES_ENV, raw)) from exc
    return max(1, n)


def pool_step_rows_needed(
    *, seats: int, verify_tokens: int, top_k: int, local_experts: int, resident_rows: int
) -> int:
    """Rows (LRU + staging = scratch) one captured decode step can demand on a
    rank: the Task #40 overflow-impossible bound of ``expert_pool_device.step``
    -- every distinct non-resident expert of the step needs a victim or a
    staging row -- over ``seats x verify_tokens x top_k`` routed ids, capped by
    how many non-resident experts the rank has at all."""
    ids = int(seats) * int(verify_tokens) * int(top_k)
    return int(min(ids, max(int(local_experts) - int(resident_rows), 0)))


def pool_step_waves_needed(*, need_rows: int, scratch_rows: int) -> int:
    """H95: ``ceil(min(ids, E-R) / Scratch)`` -- the overflow waves a captured
    step needs when Scratch (LRU + staging) rows serve one wave."""
    return max(1, -(-int(need_rows) // max(1, int(scratch_rows))))


def pool_step_rows_check(
    fits: Sequence[DRankResidency],
    *,
    seats: Optional[int],
    verify_tokens: Optional[int],
    top_k: Optional[object],
    pool_mode: bool,
    marker: str,
    label: str,
    waves: int = 1,
) -> Tuple[Tuple[str, ...], Optional[str]]:
    """H91b: the per-step row bound at D's seat count, per rank.

    Measured by the Form-A bs2 audit: at bs1 a verify step routes 4 x 10 = 40
    ids, at bs2 80 -- and a worker with Scratch 48 then raises 'Step ids exceed
    the LRU rows plus the staging rows' while the bs2 verify graph is CAPTURED
    (loud, every boot). Refused here with the numbers instead.

    H95: with ``waves`` = FLLIPER_OPT_MOE_POOL_OVERFLOW_WAVES >= 2 the bound is
    ``min(ids, E-R) <= waves x Scratch`` -- the scratch no longer grows with
    the seats, the number of waves a graph captures does (per rank, named in
    the line)."""
    if seats is None or not pool_mode:
        return (), None
    if verify_tokens is None or top_k is None:
        return (
            (
                "%s FRACTION-SOLVE %s POOL-SCHRITT (H91b) ENTFAELLT: verify window "
                "or top_k unknown (no verify form passed) -- the "
                "Row bound per step at %d seat(s) is NICHT geprueft"
                % (marker, label, int(seats)),
            ),
            None,
        )
    need = [
        pool_step_rows_needed(
            seats=int(seats),
            verify_tokens=int(verify_tokens),
            top_k=int(top_k),
            local_experts=f.local_experts,
            resident_rows=f.resident_rows,
        )
        for f in fits
    ]
    w = max(1, int(waves))
    short = [f.rank for f, n in zip(fits, need) if w * int(f.scratch_rows) < n]
    wave_text = ""
    if w > 1:
        wave_text = (
            " -- H95 Ueberlaufwellen (%s=%d): Schranke min(Ids, E-R) <= %d x Scratch, "
            "Wellen je Rang %s"
            % (
                POOL_OVERFLOW_WAVES_ENV,
                w,
                w,
                [
                    pool_step_waves_needed(need_rows=n, scratch_rows=int(f.scratch_rows))
                    for f, n in zip(fits, need)
                ],
            )
        )
    line = (
        "%s FRACTION-SOLVE %s POOL-SCHRITT (H91b): %d seat(s) x %d verify rows x "
        "top_k %d = %d ids per step -> rows (LRU+staging) required per rank %s = "
        "min(Ids, E-R), Scratch gegeben %s%s%s"
        % (
            marker,
            label,
            int(seats),
            int(verify_tokens),
            int(top_k),
            int(seats) * int(verify_tokens) * int(top_k),
            need,
            [int(f.scratch_rows) for f in fits],
            wave_text,
            (" -- TOO SMALL on rank %s" % short) if short else " -- passt",
        )
    )
    if not short:
        return (line,), None
    if w > 1:
        refusal = (
            "W-SITZE D-pool step: with %d seat(s) requires a decode step per rank "
            "%s Zeilen (LRU+Staging), %d Ueberlaufwellen x FLLIPER_MOE_SCRATCH_SLOTS %s "
            "tragen %s -- Rang %s wirft beim Capture des bs%d-Graphen 'Step ids exceed "
            "the LRU rows plus the staging rows'; raise %s or raise scratch there"
            % (
                int(seats),
                need,
                w,
                [int(f.scratch_rows) for f in fits],
                [w * int(f.scratch_rows) for f in fits],
                short,
                int(seats),
                POOL_OVERFLOW_WAVES_ENV,
            )
        )
        return (line,), refusal
    refusal = (
        "W-SITZE D-pool step: with %d seat(s) requires a decode step per rank "
        "%s rows (LRU+Staging), FLLIPER_MOE_SCRATCH_SLOTS gives %s -- rank %s "
        "throws during capture of the bs%d graph 'Step ids exceed the LRU rows plus the "
        "staging rows'; raise scratch there (lowering the fraction holds the budget) "
        "oder --max-running-requests/--d-bs senken"
        % (
            int(seats),
            need,
            [int(f.scratch_rows) for f in fits],
            short,
            int(seats),
        )
    )
    return (line,), refusal


def seat_scratch_for(
    *, seats: int, verify_tokens: int, top_k: int, local_experts: int,
    max_rows: int, waves: int, staging_rows: int = POOL_STAGING_DEFAULT,
) -> Optional[Tuple[int, int]]:
    """H95: the SMALLEST scratch (LRU + staging) that makes the captured step
    of ``seats`` exact on a rank holding ``max_rows`` rows, and the residents
    it leaves: ``(scratch, R)`` with ``R = max_rows - scratch`` and
    ``min(ids, E - R) <= waves x scratch``; ``None`` when no split of the rows
    does it. Without waves (``waves = 1``) that is ``scratch = ids`` as long
    as ``ids <= E - R`` -- the H91b form (bs2 on a worker: 80) -- and nothing
    once ``ids`` reaches the rows (``E - R <= scratch`` means ``R + scratch >=
    E``, full residency; the workers hold fewer rows than E)."""
    E = int(local_experts)
    rows = min(int(max_rows), E)
    ids = int(seats) * int(verify_tokens) * int(top_k)
    w = max(1, int(waves))
    lo = max(2, int(staging_rows) + 1)
    for scratch in range(lo, rows):
        R = rows - scratch
        if R < 1:
            break
        if min(ids, E - R) <= w * scratch:
            return scratch, R
    return None


class SeatTableRow(msgspec.Struct, frozen=True, kw_only=True):
    """H95: one seat count of :func:`seat_table` -- what D pays and what the
    experts keep when ``seats`` requests decode together. GERECHNET."""

    seats: int
    ids_per_step: int
    waves: int
    #: 'mamba state pool' slots (``d_seats.mamba_slots_for_seats``).
    mamba_slots: int
    #: seat posts on the attention host (Form A TP0): mamba + spec, MiB.
    host_mamba_mib: float
    host_spec_mib: float
    #: rows each rank can hold: min(budget ceiling, card ceiling).
    max_rows: Tuple[int, ...]
    #: the given scratch per rank, the waves it needs and the fraction it
    #: leaves at ``max_rows`` (None: the given scratch cannot make the step
    #: exact at this seat count).
    scratch_given: Tuple[int, ...]
    waves_given: Tuple[int, ...]
    fraction_given: Tuple[Optional[float], ...]
    #: the smallest exact scratch per rank and the fraction it leaves.
    scratch_min: Tuple[Optional[int], ...]
    fraction_max: Tuple[Optional[float], ...]
    #: the plan's own refusal at the GIVEN fractions/scratch (budget/card/step).
    refusal: Optional[str]
    #: H95c (FLLIPER_OPT_PDFLIP_D_SEAT_VRAM): the rows each rank RUNS with in a
    #: phase of ``seats`` -- the boot books the cap (``max_rows`` of the last
    #: row), the attention host adds ``seat_extra`` rows from the Mamba pages
    #: the phase does not map (``d_seat_vram.seat_vram_rows``). None = not
    #: computed (switch off / no geometry).
    runtime_rows: Optional[Tuple[int, ...]] = None
    seat_extra: Optional[Tuple[int, ...]] = None
    #: the host's mapped Mamba+expert-seat MiB in this phase, and the cap's
    seat_mapped_mib: Optional[float] = None
    seat_cap_mib: Optional[float] = None
    #: the host's GDN slots handed out in this phase (``phase_slot_limit``)
    seat_slot_limit: Optional[int] = None


def _fraction_of(E: int, R: Optional[int]) -> Optional[float]:
    if R is None or R < 1:
        return None
    f = math.floor(int(R) * 1000 / int(E)) / 1000.0
    while f > 0.0 and resident_rows(E, f) > R:
        f = round(f - 0.001, 3)
    return f if f > 0.0 else None


def seat_table_row(
    plan: "DResidencyPlan", *, seats: int, verify_tokens: int, top_k: int,
    waves: int, host_rank: int = 0,
) -> SeatTableRow:
    """H95: the table row of one seat count from the D-FRACTION-SOLVE of that
    seat count (``plan_d_residency(seats=n)``, which re-books the seat posts
    with :func:`seat_rebook`) -- no second pricing."""
    from flliper.srt.pdflip.d_seats import mamba_slots_for_seats

    fits = list(plan.fits)
    cards = {c.rank: c for c in (plan.card_fits or ())}
    ids = int(seats) * int(verify_tokens) * int(top_k)
    max_rows, s_given, w_given, f_given, s_min, f_max = [], [], [], [], [], []
    for f in fits:
        rows = int(f.ceiling_max_rows)
        c = cards.get(f.rank)
        if c is not None:
            rows = min(rows, int(c.ceiling_max_rows))
        rows = min(rows, int(f.local_experts))
        max_rows.append(rows)
        E = int(f.local_experts)
        S = int(f.scratch_rows)
        R = rows - S
        need = min(ids, max(E - R, 0))
        w_need = pool_step_waves_needed(need_rows=need, scratch_rows=S)
        s_given.append(S)
        w_given.append(w_need)
        f_given.append(_fraction_of(E, R) if (R >= 1 and w_need <= max(1, int(waves))) else None)
        best = seat_scratch_for(
            seats=seats, verify_tokens=verify_tokens, top_k=top_k, local_experts=E,
            max_rows=rows, waves=waves, staging_rows=int(f.staging_rows))
        s_min.append(None if best is None else best[0])
        f_max.append(None if best is None else _fraction_of(E, best[1]))
    host = next((f for f in fits if f.rank == host_rank), fits[0] if fits else None)
    return SeatTableRow(
        seats=int(seats), ids_per_step=ids, waves=max(1, int(waves)),
        mamba_slots=mamba_slots_for_seats(int(seats)),
        host_mamba_mib=float(host.mamba_mib) if host is not None else 0.0,
        host_spec_mib=float(host.spec_mib) if host is not None else 0.0,
        max_rows=tuple(max_rows), scratch_given=tuple(s_given),
        waves_given=tuple(w_given), fraction_given=tuple(f_given),
        scratch_min=tuple(s_min), fraction_max=tuple(f_max), refusal=plan.refusal,
    )


class SeatVramForm(msgspec.Struct, frozen=True, kw_only=True):
    """H95c: the geometry of the seat posts that become pages per phase --
    the GDN temporal state per rank and the expert row per MoE layer.
    GERECHNET from the checkpoint config; the runtime recomputes k(n) exactly
    over its real tensors (``d_seat_vram.SeatVram``)."""

    #: bytes of ONE slot of ONE GDN layer per rank (0 = no GDN state there)
    temporal_slot_bytes: Tuple[int, ...]
    gdn_layers: int
    #: bytes of ONE expert row of ONE MoE layer (all its tensors)
    expert_row_bytes: int
    moe_layers: int
    granule: int = 2 << 20
    #: the part of ``expert_row_bytes`` in tensors too small to unmap (the
    #: scales), GESCHAETZT as row - packed int4 weights; 0 = unknown
    small_row_bytes: int = 0
    #: NF-GGUF G5: bytes of one expert row of EACH MoE layer (header), when the layers carry
    #: unequal rows (a UD GGUF mixes quant types across layers); () = every layer is
    #: ``expert_row_bytes`` (every INT4/AWQ/FP8 checkpoint: unchanged). ``expert_row_bytes`` stays
    #: the mean so that moe_layers x row is the sum the D ranks (which hold all layers) pay.
    row_bytes_by_layer: Tuple[int, ...] = ()


def seat_vram_form(
    text_cfg: Mapping[str, object], *, ssm_dtype: Optional[str], rank_tp_ratio: str,
    n_ranks: int, expert_row_bytes: float, moe_layers: int,
    expert_row_bytes_by_layer: Optional[Sequence[float]] = None,
) -> Optional[SeatVramForm]:
    """H95c: :class:`SeatVramForm` from the config, the D group's
    --mamba-ssm-dtype and --rank-tp-ratio (the GDN value heads split like the
    attention); None without a linear-attention geometry."""
    try:
        hv = int(text_cfg.get("linear_num_value_heads") or 0)
        v = int(text_cfg.get("linear_value_head_dim") or 0)
        k = int(text_cfg.get("linear_key_head_dim") or 0)
        kinds = list(text_cfg.get("layer_types") or ())
    except (TypeError, ValueError):
        return None
    gdn = sum(1 for x in kinds if str(x) == "linear_attention")
    if hv <= 0 or v <= 0 or k <= 0 or gdn <= 0:
        return None
    dtype = str(ssm_dtype or text_cfg.get("mamba_ssm_dtype") or "float32")
    eb = _DTYPE_BYTES.get(dtype.replace("torch.", ""), 4)
    try:
        ratios = [float(x) for x in str(rank_tp_ratio).split(",") if str(x).strip()]
    except ValueError:
        ratios = []
    if len(ratios) != int(n_ranks) or sum(ratios) <= 0:
        ratios = [1.0] * int(n_ranks)
    total = sum(ratios)
    heads = [int(round(hv * r / total)) for r in ratios]
    row = int(round(float(expert_row_bytes)))
    try:
        inter = int(text_cfg.get("moe_intermediate_size") or 0)
        hidden = int(text_cfg.get("hidden_size") or 0)
    except (TypeError, ValueError):
        inter = hidden = 0
    packed = 3 * inter * hidden // 2  # w13 (2 x I x H) + w2 (I x H) at 4 bit
    small = row - packed if 0 < packed < row and (row - packed) * 10 < row else 0
    # NF-GGUF G5: unequal rows per layer (header) -> the per-layer form. The "4 bit packed + scales"
    # split above is an INT4 assumption; a GGUF row has no scale tensor (the quant blocks carry
    # them), so small stays 0 there -- stated, not guessed.
    by_layer: Tuple[int, ...] = ()
    if expert_row_bytes_by_layer and _elr.nonuniform(expert_row_bytes_by_layer):
        by_layer = tuple(int(round(float(x))) for x in expert_row_bytes_by_layer)
        small = 0
    return SeatVramForm(
        temporal_slot_bytes=tuple(h * v * k * eb for h in heads), gdn_layers=gdn,
        expert_row_bytes=row, moe_layers=int(moe_layers), small_row_bytes=int(small),
        row_bytes_by_layer=by_layer)


def _seat_vram_columns(rows: Sequence[SeatTableRow], form: SeatVramForm) -> Tuple[SeatTableRow, ...]:
    """H95c: fill the runtime columns of a full table (n = 1..cap)."""
    from flliper.srt.pdflip import d_seat_vram as dsv
    from flliper.srt.pdflip.d_seats import mamba_slots_for_seats

    cap = len(rows)
    if cap < 1:
        return tuple(rows)
    cap_rows = rows[-1].max_rows
    size = mamba_slots_for_seats(cap)
    g = int(form.granule)
    per_rank = []
    for r, rows_cap in enumerate(cap_rows):
        sb = int(form.temporal_slot_bytes[r]) if r < len(form.temporal_slot_bytes) else 0
        x_max = max(0, int(rows[0].max_rows[r]) - int(rows_cap))
        if sb <= 0 or x_max <= 0:
            per_rank.append(None)
            continue
        slot = dsv.SlotTensorGeom("gdn_temporal", form.gdn_layers, size + 1, sb,
                                  dsv.align_up(form.gdn_layers * (size + 1) * sb, g))
        # the tensors whose seat rows can be unmapped: with the small part known,
        # w13 (2/3 of the packed row) and w2 (1/3) -- each rounds on its own,
        # as the runtime's do; unknown: one tensor per layer
        packed = int(form.expert_row_bytes) - int(form.small_row_bytes)
        parts = ((packed * 2 // 3, packed - packed * 2 // 3) if form.small_row_bytes
                 else (int(form.expert_row_bytes),))
        if form.row_bytes_by_layer and len(form.row_bytes_by_layer) >= int(form.moe_layers):
            # NF-GGUF G5: each layer's own row (one tensor per layer, small_row_bytes is 0)
            rows_t = [dsv.RowTensorGeom("layer%d.0" % i, int(rows_cap), int(rows_cap) + x_max,
                                        int(form.row_bytes_by_layer[i]),
                                        dsv.align_up((int(rows_cap) + x_max) * int(form.row_bytes_by_layer[i]), g))
                      for i in range(int(form.moe_layers))]
        else:
            rows_t = [dsv.RowTensorGeom("layer%d.%d" % (i, j), int(rows_cap), int(rows_cap) + x_max,
                                        rb, dsv.align_up((int(rows_cap) + x_max) * rb, g))
                      for i in range(int(form.moe_layers)) for j, rb in enumerate(parts)]
        per_rank.append(dsv.seat_vram_rows([slot], rows_t, cap=cap, pool_size=size,
                                           extra_max=x_max, granule=g))
    out = []
    for i, row in enumerate(rows):
        extra = tuple(0 if pr is None else int(pr[i].extra_rows) for pr in per_rank)
        host = next((pr[i] for pr in per_rank if pr is not None), None)
        out.append(msgspec.structs.replace(
            row,
            runtime_rows=tuple(int(c) + e for c, e in zip(cap_rows, extra)),
            seat_extra=extra,
            seat_mapped_mib=None if host is None else round(host.mapped / MIB, 1),
            seat_cap_mib=None if host is None else round(host.cap_mapped / MIB, 1),
            seat_slot_limit=None if host is None else int(host.slot_limit),
        ))
    return tuple(out)


def seat_fixed_mib(rows: Sequence[SeatTableRow], form: "SeatVramForm",
                   value: Optional[str]) -> Tuple[float, ...]:
    """H95c: per rank the MiB the reserved seat rows cost at EVERY seat count
    -- the rows of tensors too small to unmap (the scales:
    ``form.small_row_bytes`` per row and MoE layer). GESCHAETZT; the runtime
    line ``PDFLIP D-SEAT-VRAM`` names the exact figure (fixed_mib)."""
    if not value or not form.small_row_bytes:
        return ()
    xs = [int(v) for v in value.split(",")]
    return tuple(round(x * form.small_row_bytes * form.moe_layers / MIB, 1) for x in xs)


def seat_expert_rows_value(rows: Sequence[SeatTableRow]) -> Optional[str]:
    """H95c: FLLIPER_PDFLIP_D_SEAT_EXPERT_ROWS for the launcher -- per rank the
    rows the runtime may reserve: k(1) + 1 (one row of margin for the
    runtime's exact granule arithmetic), at most rows(1) - rows(cap)."""
    if not rows or rows[0].seat_extra is None:
        return None
    first, last = rows[0], rows[-1]
    vals = []
    for r, k in enumerate(first.seat_extra):
        room = max(0, int(first.max_rows[r]) - int(last.max_rows[r]))
        vals.append(min(room, int(k) + 1) if int(k) > 0 else 0)
    return ",".join(str(v) for v in vals)


class KvStageTable(msgspec.Struct, frozen=True, kw_only=True):
    """D's KV stage form on the attention host (Form A TP0), for the
    launcher -- COMPUTED; the runtime recomputes every (n, stage) cell over
    its real tensors and refuses a form its pages cannot fund.

    The stages trade expert rows for KV: the boot maps S0's KV and ``rows``
    stage rows ON (they are scratch rows moved into the seat rows, so the boot
    books exactly the priced bank); a stage j > 0 unmaps ``stage_rows[j]`` of
    them for its KV prefix. ``max_by_seats[n-1]``: the highest stage a phase
    of n seats may take -- the DEFAULT keeps every captured batch at the waves
    it has without stages (variant B: no extra wave), until a measurement
    prices an extra wave."""

    tokens: Tuple[int, ...]
    #: the rows stage j's KV above S0 unmaps (0 for S0)
    stage_rows: Tuple[int, ...]
    #: the stage rows ON in the boot form: the top stage's rows + 1 (the
    #: runtime's exact granule arithmetic; a spare row is an LRU row at S2)
    rows: int
    max_by_seats: Tuple[int, ...]
    #: per n: the rows (LRU + staging) the n-seat phase needs for the waves
    #: its batches have without stages, and per (n, j) the rows it would have
    need: Tuple[int, ...]
    capacity: Tuple[Tuple[int, ...], ...]
    scratch: int
    host_rank: int
    row_mib: float
    kv_cell_bytes: int
    #: per batch b: the ids' row demand D(b) and today's (stage-free) waves
    demand: Tuple[int, ...] = ()
    waves: Tuple[int, ...] = ()
    #: 29.09. (Grundgesetz, stages below the booked S0): the rows the unbooked
    #: KV between the floor stage and the booked S0 funds -- ON at the floor,
    #: an addition to the booked bank (``rows`` includes them)
    low_rows: int = 0

    def capture_waves(self, max_by_seats: Sequence[int]) -> Tuple[int, ...]:
        """Per batch b = 1..cap: the waves b's captured step needs under a
        ``max_by_seats`` row -- the capture floor of b is the fewest rows of
        ANY phase n >= b at its highest stage (a 6-seat phase at S1 replays
        the bs2 graph too), exactly as ``d_seat_vram.capture_floors``."""
        out = []
        cap = len(self.capacity)
        for b in range(1, cap + 1):
            rows = min(self.capacity[n - 1][min(int(max_by_seats[n - 1]),
                                                len(self.tokens) - 1)]
                       for n in range(b, cap + 1))
            d = self.demand[b - 1]
            out.append(max(1, -(-d // max(1, rows))) if d > 0 else 1)
        return tuple(out)

    def extra_waves(self, max_by_seats: Sequence[int]) -> Tuple[int, ...]:
        """Per batch b = 1..cap: the waves a ``max_by_seats`` row adds to b's
        captured step over today's (``capture_waves`` minus ``waves``)."""
        return tuple(w - t for w, t in zip(self.capture_waves(max_by_seats), self.waves))


def kv_stage_rows_from(span_tokens: int, cell_bytes: int, row_bytes: int) -> int:
    """The stage rows a KV span of ``span_tokens`` above the BORN stage
    unmaps -- ``ceil(span x cell / row)``, one ceil over the whole span from
    the born stage (the floor when one is set), exactly the rank's
    ``stage_vram_cells`` arithmetic (the budget is the born form). 0 without a
    span, a cell or a row."""
    if int(span_tokens) <= 0 or int(cell_bytes) <= 0 or int(row_bytes) <= 0:
        return 0
    return -(-int(span_tokens) * int(cell_bytes) // int(row_bytes))


def kv_stage_net_rows(stage_tokens: int, floor_span_tokens: int, cell_bytes: int,
                      row_bytes: int) -> int:
    """01.10. (y6n): the rows a rank's scratch gives up for the KV of
    the stage ``stage_tokens`` above S0 when ``floor_span_tokens`` of KV below
    S0 are born unmapped (the floor ladder): the stage rows from the floor
    (:func:`kv_stage_rows_from`) minus the rows the unmapped span funds
    (rounded DOWN, ``KvStageTable.low_rows``). Without a floor the plain
    ``ceil(stage x cell / row)``; with one it is that or one more -- the
    remainder the rounded-down low rows leave unfunded."""
    fs = max(0, int(floor_span_tokens))
    total = kv_stage_rows_from(int(stage_tokens) + fs, cell_bytes, row_bytes)
    low = (fs * int(cell_bytes) // int(row_bytes)) if fs and int(row_bytes) > 0 else 0
    return max(0, int(total) - int(low))


def kv_stage_table(
    rows: Sequence[SeatTableRow], form: SeatVramForm, *, kv_cell_bytes: int, kv_tokens: int,
    local_experts: int, verify_tokens: int, top_k: int, host_rank: int = 0,
    steps: Sequence[float] = (0.5, 1.0), staging_rows: int = 0,
    why: Optional[List[str]] = None, floor_tokens: int = 0,
) -> Optional[KvStageTable]:
    """The stage form over the H95 seat table (n = 1..cap).

    Stage tokens: S0 = ``kv_tokens`` (the priced 262k), then S0 x (1 + step).
    A stage row is an expert row minus its scales (the parts the runtime can
    unmap: ``expert_row_bytes - small_row_bytes`` per MoE layer).

    The wave rule, per batch b: today a captured step of b seats routes
    D(b) = min(b x verify x top_k, E - R) ids over C = scratch rows in
    W(b) = ceil(D(b) / C) waves, i.e. it needs ceil(D(b) / W(b)) rows. A phase
    of n seats replays every b <= n; at stage j it has C + seat_extra(n) -
    stage_rows[j] rows. The highest j with that >= the need of every b <= n is
    ``max_by_seats[n-1]`` -- no batch gains a wave. None when the geometry is
    incomplete (no KV cell, no scratch) or when the scratch cannot give the top
    stage's rows and keep its staging (C - S <= staging); ``why`` (a list)
    then gets the reason with its numbers."""
    def _none(reason: str) -> None:
        if why is not None:
            why.append(reason)
        return None

    if not rows or int(kv_cell_bytes) <= 0 or int(kv_tokens) <= 0:
        return _none("no KV cell (rows %d, kv_cell_bytes %d, kv_tokens %d)"
                     % (len(rows or ()), int(kv_cell_bytes), int(kv_tokens)))
    h = int(host_rank)
    last = rows[-1]
    if h >= len(last.scratch_given):
        return _none("no scratch for rank %d in the seat table" % h)
    C = int(last.scratch_given[h])
    R = int(last.max_rows[h]) - C
    row_bytes = (int(form.expert_row_bytes) - int(form.small_row_bytes)) * int(form.moe_layers)
    if form.row_bytes_by_layer and len(form.row_bytes_by_layer) >= int(form.moe_layers):
        # NF-GGUF G5: the sum over the layers (D holds all of them), no scale part to subtract
        row_bytes = sum(int(x) for x in form.row_bytes_by_layer[: int(form.moe_layers)]) - (
            int(form.small_row_bytes) * int(form.moe_layers))
    if C <= 0 or row_bytes <= 0:
        return _none("no scratch geometry (scratch %d, stage row %d B)" % (C, row_bytes))
    t0 = int(kv_tokens)
    up = (t0,) + tuple(t0 + int(round(t0 * float(s))) for s in steps)
    # 29.09. (basic law): stages BELOW the booked S0 at the
    # floor's granularity (floor, 2 x floor, ... < S0). The booked plan still
    # prices S0's KV; the KV between the floor and S0 is born unmapped and its
    # bytes fund ``low`` more expert rows (rounded DOWN: never a byte more than
    # the unmapped KV). The stage rows count from the floor -- the born form the
    # rank's cells are measured against (``d_seat_vram.stage_vram_cells``: the
    # budget is the boot form at tokens[0] with ``rows`` ON), ONE ceil over the
    # whole span (``kv_stage_rows_from``). S0 and every stage above keep
    # today's rows wherever the floor span is whole rows; where it is not, the
    # remainder the rounded-down ``low`` left unfunded costs that stage one
    # row (y6n 01.10., TP2: low 8 of 8.96 + ceil(10.24) = 19 counted,
    # ceil(19.2) = 20 cut at the top -> the cell funded 0 rows, the table 1,
    # the capture C 46 x 2 waves < 93 ids).
    fl = int(floor_tokens or 0)
    below = tuple(range(fl, t0, fl)) if 0 < fl < t0 else ()
    cell = int(kv_cell_bytes)
    low = ((t0 - below[0]) * cell // row_bytes) if below else 0
    tokens = below + up
    stage_rows = tuple(kv_stage_rows_from(int(t) - int(tokens[0]), cell, row_bytes)
                       for t in tokens)
    S = int(stage_rows[-1]) + 1
    if C + low - S <= max(1, int(staging_rows)):
        return _none(
            "Scratch too small for the top stage: C %d - S %d = %d <= Staging %d "
            "(stages %s token, stage rows %s at %d B/token and %.1f MiB/row) -- "
            "D runs a fixed %d tokens"
            % (C, S, C - S, max(1, int(staging_rows)), ",".join(str(t) for t in tokens),
               ",".join(str(r) for r in stage_rows), int(kv_cell_bytes), row_bytes / 2**20, t0))
    E = int(local_experts)
    per_seat = int(verify_tokens) * int(top_k)
    need_b, demand, waves = [], [], []
    for b in range(1, len(rows) + 1):
        d = min(b * per_seat, max(E - R, 0))
        w = max(1, -(-d // C))
        need_b.append(-(-d // w) if d > 0 else 0)
        demand.append(d)
        waves.append(w)
    need, cap_rows, max_by = [], [], []
    for n, row in enumerate(rows, start=1):
        need_n = max(need_b[:n])
        extra = int(row.seat_extra[h]) if row.seat_extra and h < len(row.seat_extra) else 0
        caps = tuple(C + low + extra - int(r) for r in stage_rows)
        need.append(need_n)
        cap_rows.append(caps)
        max_by.append(max([j for j, c in enumerate(caps) if c >= need_n] or [0]))
    return KvStageTable(
        tokens=tokens, stage_rows=stage_rows, rows=S, max_by_seats=tuple(max_by),
        need=tuple(need), capacity=tuple(cap_rows), scratch=C, host_rank=h,
        row_mib=round(row_bytes / MIB, 2), kv_cell_bytes=int(kv_cell_bytes),
        demand=tuple(demand), waves=tuple(waves), low_rows=int(low))


def kv_stage_trim_cell(fit: "DRankResidency", host_rank: int = 0) -> int:
    """S3g: the bytes per GLOBAL token a KV stage above S0 maps on this
    rank -- the "Trim-Zelle". The attention host trims every KV tensor it has
    (its whole cell). A Form A worker holds NO QSA keys
    (``qsa_index_on_rank = not this_rank_is_form_a_worker()``, S0) -- the
    768 B/token its cell prices are no tensor on the card -- so it stages only
    its token-cut full-attention share (share x FA cell). rc12z30b (28.09.,
    -st, no cut): S3g/(d) gave each byteless worker 3 stage rows for
    those phantom keys; nothing was born trimmed there ('KV-STAGE ... born=0'),
    the worker computed no capture floor and captured with the rows OFF --
    TP2 C 45 x 2 waves < 92 ids, 'Step ids exceed the LRU rows plus the
    staging rows'. 0 = no KV to stage."""
    if int(fit.rank) == int(host_rank):
        return int(fit.kv_cell_bytes)
    return int(getattr(fit, "kv_stage_cell_bytes", 0) or 0)


class KvStageGroup(msgspec.Struct, frozen=True, kw_only=True):
    """S3g: the KV stage form over EVERY rank that holds KV -- one
    :class:`KvStageTable` per KV rank (the attention host first), each from
    the same function (``kv_stage_table``) with the rank's own trim cell and
    scratch. The stage tokens and the highest stage per seat count are
    REPLICATED (every rank chooses the same stage at the wake); the stage rows
    are per rank. In S0 a rank's stage rows are rows of its expert bank --
    booked as residency in the FRACTION-SOLVE (scratch -> seat rows, no new
    byte); a wake to S_j unmaps ``stage_rows[j]`` of them over the H95c row
    switch (``set_seat_rows_on``) for the stage's KV. Form A: the host's table
    is's (ROWS=33); a byteless worker holds no KV and gets no table."""

    tables: Tuple[KvStageTable, ...]
    n_ranks: int

    @property
    def host(self) -> KvStageTable:
        return self.tables[0]

    @property
    def tokens(self) -> Tuple[int, ...]:
        return self.host.tokens

    @property
    def rows(self) -> int:
        return self.host.rows

    @property
    def rows_by_rank(self) -> Tuple[int, ...]:
        out = [0] * int(self.n_ranks)
        for t in self.tables:
            out[int(t.host_rank)] = int(t.rows)
        return tuple(out)

    @property
    def max_by_seats(self) -> Tuple[int, ...]:
        """Per n: the highest stage EVERY KV rank keeps at its waves."""
        return tuple(min(int(t.max_by_seats[i]) for t in self.tables)
                     for i in range(len(self.host.max_by_seats)))

    @property
    def waves(self) -> Tuple[int, ...]:
        return tuple(max(int(t.waves[i]) for t in self.tables)
                     for i in range(len(self.host.waves)))

    def capture_waves(self, max_by_seats: Sequence[int]) -> Tuple[int, ...]:
        per = [t.capture_waves(max_by_seats) for t in self.tables]
        return tuple(max(w[i] for w in per) for i in range(len(per[0])))

    def extra_waves(self, max_by_seats: Sequence[int]) -> Tuple[int, ...]:
        per = [t.extra_waves(max_by_seats) for t in self.tables]
        return tuple(max(w[i] for w in per) for i in range(len(per[0])))


def kv_stage_group(
    rows: Sequence[SeatTableRow], form: SeatVramForm, fits: Sequence["DRankResidency"], *,
    verify_tokens: int, top_k: int, host_rank: int = 0, steps: Sequence[float] = (0.5, 1.0),
    why: Optional[List[str]] = None, floor_tokens: int = 0,
) -> Optional[KvStageGroup]:
    """S3g: :class:`KvStageGroup` over the FRACTION-SOLVE's ``fits`` --
    the host's table as before, then one per worker whose trim cell is > 0
    (the token cut gave it a full-attention share). Every table takes the
    host's S0 (the tokens are the group's) and the same stage steps. None
    (``why`` gets the rank and the reason) when a KV rank's table cannot be
    built: its scratch cannot give its top stage's rows and keep its staging
    -- a stage one rank cannot fund is a stage no rank may choose."""
    fits = list(fits or ())
    host = next((f for f in fits if int(f.rank) == int(host_rank)), None)
    if host is None:
        if why is not None:
            why.append("no Attention-Host %d in plan" % host_rank)
        return None
    tables = []
    for f in [host] + sorted((f for f in fits if int(f.rank) != int(host_rank)
                              and kv_stage_trim_cell(f, host_rank) > 0),
                             key=lambda f: int(f.rank)):
        sub: List[str] = []
        t = kv_stage_table(
            rows, form, kv_cell_bytes=kv_stage_trim_cell(f, host_rank),
            kv_tokens=int(host.kv_tokens), local_experts=int(f.local_experts),
            verify_tokens=int(verify_tokens), top_k=int(top_k), host_rank=int(f.rank),
            steps=steps, staging_rows=int(f.staging_rows), why=sub,
            floor_tokens=int(floor_tokens))
        if t is None:
            if why is not None:  # the host's reason reads as in
                why.append(("" if f is host else "rank %d: " % int(f.rank))
                           + ("; ".join(sub) or "without reason"))
            return None
        tables.append(t)
    n = max(len(rows[-1].scratch_given) if rows else 0, 1 + max(int(f.rank) for f in fits))
    return KvStageGroup(tables=tuple(tables), n_ranks=n)


def describe_kv_stage_residency(group: KvStageGroup, *, marker: str, label: str) -> Tuple[str, ...]:
    """S3g, one FRACTION-SOLVE line per KV rank: its stage rows booked as
    residency in S0 and what each stage takes of them for its KV."""
    out = []
    for t in group.tables:
        space = (int(t.tokens[-1]) - int(t.tokens[0])) * int(t.kv_cell_bytes) / MIB
        low = int(getattr(t, "low_rows", 0) or 0)
        out.append(
            "%s FRACTION-SOLVE %s D-KV-STUFEN RESIDENZ (#239 S3g) rang%d: %d stage rows "
            "(%.1f MiB) are in S0 expert rows of the bank (Scratch %d -> %d, seat rows +%d, "
            "%s) for the unmapped stage space %.1f MiB (trim cell %d B/Tok x "
            "%d Tok); S1..S%d cut off %s of it at Wake (H95c row break) -- COMPUTED"
            % (marker, label, int(t.host_rank), int(t.rows), int(t.rows) * float(t.row_mib),
               # the scratch the rank is given: the low rows are NEW bank rows
               # (their KV below S0 is born unmapped), only the rest leaves it
               int(t.scratch), int(t.scratch) - (int(t.rows) - low), int(t.rows),
               ("%d of these freshly from the unmapped KV under S0" % low) if low
               else "kein neues Byte", space,
               int(t.kv_cell_bytes), int(t.tokens[-1]) - int(t.tokens[0]),
               len(t.tokens) - 1, list(t.stage_rows[1:])))
    return tuple(out)


def seat_table(
    plan_for_seats, *, seats_max: int, verify_tokens: int, top_k: int, waves: int,
    host_rank: int = 0, seat_vram: Optional[SeatVramForm] = None,
) -> Tuple[SeatTableRow, ...]:
    """H95: n = 1..``seats_max`` -> :class:`SeatTableRow`. ``plan_for_seats(n)``
    is the D-FRACTION-SOLVE at ``n`` seats (the launcher passes a closure
    over its own ``plan_d_residency`` arguments). H95c: with ``seat_vram``
    every row also carries the rows D RUNS with in that phase (the boot books
    the cap, the host gets the seat rows the unmapped Mamba pages fund)."""
    rows = tuple(
        seat_table_row(
            plan_for_seats(n), seats=n, verify_tokens=verify_tokens, top_k=top_k,
            waves=waves, host_rank=host_rank)
        for n in range(1, max(1, int(seats_max)) + 1)
    )
    if seat_vram is not None:
        rows = _seat_vram_columns(rows, seat_vram)
    return rows


def describe_seat_table(rows: Sequence[SeatTableRow], *, marker: str, label: str) -> Tuple[str, ...]:
    """One line per seat count, the numbers the dynamic D phase runs on."""

    def _f(v):
        return "-" if v is None else "%.3f" % v

    def _i(v):
        return "-" if v is None else "%d" % v

    out = []
    for r in rows:
        runtime = ""
        if r.runtime_rows is not None:
            # H95c: what the phase RUNS with -- the boot books the last row (the
            # cap), the host adds the seat rows the unmapped Mamba pages fund
            runtime = (
                " | H95c runtime rows %s (seat rows %s vs n=%d), GDN slots 1..%s "
                "mapped, host Mamba+seat rows %s of %s MiB (cap)"
                % (list(r.runtime_rows), ["+%d" % e for e in (r.seat_extra or ())],
                   len(rows), "-" if r.seat_slot_limit is None else r.seat_slot_limit,
                   "-" if r.seat_mapped_mib is None else "%.1f" % r.seat_mapped_mib,
                   "-" if r.seat_cap_mib is None else "%.1f" % r.seat_cap_mib))
        out.append(
            "%s FRACTION-SOLVE %s D-SITZE (H95) n=%d: %d ids/step, wave cap %d | "
            "Rows per rank (budget+card) %s | Scratch given %s -> waves %s, FR %s | "
            "Scratch min %s -> FR max %s | GDN-Slots %d, Host-Posten Mamba %.1f + Spec %.1f "
            "MiB%s | %s -- GERECHNET"
            % (
                marker, label, r.seats, r.ids_per_step, r.waves,
                list(r.max_rows), list(r.scratch_given), list(r.waves_given),
                [_f(x) for x in r.fraction_given], [_i(x) for x in r.scratch_min],
                [_f(x) for x in r.fraction_max], r.mamba_slots, r.host_mamba_mib,
                r.host_spec_mib, runtime,
                "passt bei gegebener Form" if r.refusal is None
                else "VERWEIGERT bei gegebener Form: " + r.refusal[:160],
            )
        )
    return tuple(out)


def _env_true(env: Mapping[str, str], name: str) -> bool:
    return str(env.get(name, "")).strip().lower() in _TRUE


def _role_rekey_tuple(vals: Sequence, n: int) -> tuple:
    """A per-RANK tuple of a measured reference (host = first, workers = the rest) taken to ``n`` ranks by ROLE: first, the middle entry
    repeated, last (``inventory_view.role_index`` / ``propose_rules.role_rekey``)."""
    v = list(vals)
    if len(v) == n:
        return tuple(v)
    mid = v[1] if len(v) > 2 else v[-1]
    return tuple([v[0]] + [mid] * (n - 2) + [v[-1]])


def role_borrow_reference(ref, n_ranks: int, rank_tp_ratio: str):
    """NCARDS 1021 (review A1): the built-in D reference (``fnFL2``: Form A on THREE ranks, ``--rank-tp-ratio 1,0,0``) taken to ``n_ranks``
    ranks of the same Form A shape (``1,0,...,0``: rank 0 = attention host, the others expert workers) BY RANK ROLE, or ``None`` when the
    shapes do not match.  Before, any other rank count made the whole FRACTION-SOLVE ``ENTFAELLT`` -- on 2 / 4 identical cards the D budget
    was never checked, silently.  The borrowed values are UNMEASURED at this rank count (host / first worker / last worker of the
    3-rank boot): the caller names that in ``source``."""
    n = int(n_ranks)
    ref_n = len(ref.fixed_mib) if hasattr(ref, "fixed_mib") else len(ref.headroom0_mib)
    ref_shape = [x.strip() for x in str(ref.rank_tp_ratio).split(",")]
    want_shape = [x.strip() for x in str(rank_tp_ratio).split(",")]
    if (n < 2 or n == ref_n or len(ref_shape) != ref_n or ref_shape[0] != "1" or any(x != "0" for x in ref_shape[1:])
            or len(want_shape) != n or want_shape[0] != "1" or any(x != "0" for x in want_shape[1:])):
        return None
    upd = {"rank_tp_ratio": ",".join(want_shape),
           "source": "%s BORROWED BY RANK ROLE to %d ranks (host / middle worker / last worker of the %d-rank boot; UNMEASURED at this rank count)" % (
               ref.source, n, ref_n)}
    for f in ref.__struct_fields__:
        v = getattr(ref, f)
        if isinstance(v, tuple) and len(v) == ref_n:
            upd[f] = _role_rekey_tuple(v, n)
    return msgspec.structs.replace(ref, **upd)



def _reference_for(
    *,
    model_path: str,
    rank_tp_ratio: str,
    reference_logs: str,
    n_ranks: int,
    n_layers: int,
    slot_bytes: float,
    dense_repack: bool = DENSE_REPACK_OUTSIDE_POOL_DEFAULT,
    reference_seats: int = 1,
) -> Tuple[Optional[DRankReference], str]:
    """The reference for THIS form and THIS tree state (H50: H39 on/off),
    or ``(None, why_not)``. ``reference_seats`` only applies for given
    logs; the built-in references carry their seats themselves (H91b)."""
    import os

    model = os.path.basename(os.path.normpath(model_path))
    paths = [p.strip() for p in str(reference_logs or "").split(",") if p.strip()]
    if paths:
        boots = []
        for p in paths:
            with open(p, errors="replace") as fh:
                boots.append((os.path.basename(p), fh.read()))
        ref = d_rank_reference_from_logs(
            boots,
            n_ranks=n_ranks,
            n_layers=n_layers,
            slot_bytes=slot_bytes,
            model=model,
            rank_tp_ratio=rank_tp_ratio,
            max_running=reference_seats,
        )
        if ref.dense_repack_outside_pool != bool(dense_repack):
            return None, _h39_mismatch_text(
                ref.source, ref.dense_repack_outside_pool, dense_repack,
                "--d-residency-reference-logs",
            )
        return ref, ""
    ref = D_RESIDENCY_REFERENCE_FNFL2
    for cand in D_RESIDENCY_REFERENCES:
        if cand.dense_repack_outside_pool == bool(dense_repack):
            ref = cand
            break
    if (
        (ref.model != model and not _same_footprint(model_path, ref.model))
        or ref.rank_tp_ratio != rank_tp_ratio
        or len(ref.fixed_mib) != n_ranks
        or ref.dense_repack_outside_pool != bool(dense_repack)
    ):
        if (ref.model == model or _same_footprint(model_path, ref.model)) and ref.dense_repack_outside_pool == bool(dense_repack):
            borrowed = role_borrow_reference(ref, n_ranks, rank_tp_ratio)
            if borrowed is not None:
                return borrowed, ""
        return None, (
            "the built-in reference (%s) applies for %s with --rank-tp-ratio %s on %d "
            "ranks (%s), this boot runs %s with %s on %d (%s); the fixed "
            "rank items per --d-residency-reference-logs <D.log,...> from boots "
            "DIESER Form messen"
            % (
                ref.source,
                ref.model,
                ref.rank_tp_ratio,
                len(ref.fixed_mib),
                h39_state_text(ref.dense_repack_outside_pool),
                model,
                rank_tp_ratio,
                n_ranks,
                h39_state_text(bool(dense_repack)),
            )
        )
    return ref, ""


def _h39_mismatch_text(source: str, have: bool, want: bool, flag: str) -> str:
    return (
        "the reference logs %s are measured in state '%s', the D group proceeds "
        "'%s' (%s) -- on D-TP0 of the Next-Flash form there are 4354 MiB in between "
        "'weights + runtime state' and 4368 MiB privat_frei (fnFL2x150 against "
        "x158); specify %s from boots of the SAME state"
        % (source, h39_state_text(have), h39_state_text(want),
           DENSE_REPACK_OUTSIDE_POOL_ENV, flag)
    )


def plan_d_residency(
    *,
    model_path: str,
    budgets_mib: Sequence[float],
    ratios: Sequence[float],
    fractions: Sequence[float],
    scratch_rows: Sequence[int],
    rank_tp_ratio: str,
    env_d: Mapping[str, str],
    reference_logs: str,
    kv_tokens: int,
    label: str,
    marker: str,
    card_reference_logs: str = "",
    replayssm_spec: Optional[ReplaySSMSpecForm] = None,
    seats: Optional[int] = None,
    seat_graph_mib: Optional[Sequence[float]] = None,
    reference_seats: int = 1,
    fixed_record_mib: Optional[Sequence[Optional[float]]] = None,
    fixed_record_source: str = "",
    card_ledger: Optional[DCardLedger] = None,
    activation_record_mib: Optional[Sequence[Optional[float]]] = None,
    activation_record_source: str = "",
    derive_waves: bool = False,
    kv_token_shares: object = None,
    kv_dcp_cell_bytes: int = 0,
    kv_dtype_bytes: int = 0,
    owned_miss_ms: Optional[Sequence[float]] = None,
    owned_miss_source: str = "",
    owned_miss_ms_rank: Optional[Sequence[float]] = None,
    owned_miss_rank_source: str = "",
    owned_heat_records: Optional[Sequence[Mapping[str, object]]] = None,
    owned_heat_source: str = "",
    owned_extend_h2d_gbps: Optional[Sequence[Optional[float]]] = None,
    owned_extend_source: str = "",
) -> DResidencyPlan:
    """The D-FRACTION-SOLVE with the metal rules, for ``launcher``.

    S54 (19.10.): ``owned_extend_h2d_gbps`` = measured pinned H2D per
    D-rank (card sample, GB/s, rank sequence); this prices the ownership solve
    the expert copy of a D-extend per rank on its link
    (:func:`owned_extend_ms`). If a rank is missing, the term stays out (named).

    01.10. (ownership from the profiles): ``owned_miss_ms_rank`` = the cost
    per missed row PER RANK (each card on its link, from the
    rank records); the ownership solve weights the round by the
    decode-bs mix (:func:`owned_bs_weights`) and derives the form A basis
    itself (:func:`owned_base_mode` ``derive``), instead of taking the hand vector as
    basis. ``owned_heat_records`` (#276 heat records of the same
    checkpoint, :func:`owned_heat_from_records`) replace the
    even distribution of the misses; without a record it stays named.

    S3f miss record (29.09.): ``owned_miss_ms`` = the cost per
    missed expert row (host, worker) from :func:`resolve_owned_miss_ms`
    with ``owned_miss_source``; without it the ownership solve computes with the
    seed as before (byte-identical).

    ``kv_token_shares`` + ``kv_dcp_cell_bytes`` books the token cut
    of the full-attention KV across the D-ranks (uneven DCP under form A, see
    :func:`kv_token_cut_cells`); without them the computation stays byte-identical.
    ``kv_token_shares == KV_TOKEN_CUT_MAXMIN`` (S2): the planner chooses the
    shares itself (:func:`solve_kv_token_shares`); ``kv_dcp_cell_bytes`` 0
    then means: from the config (:func:`fa_kv_token_cell_bytes` with
    ``kv_dtype_bytes``).

    rc12c: ``fixed_record_mib`` = the fixed rank item from the record of the
    profile (``D_FIXED_MIB``, measured on the form that runs today); a
    ``None`` entry leaves the reference item standing. ``card_ledger`` replaces
    the H33 card from the reference boot with the card from the budget terms
    (:class:`DCardLedger`); without both the computation stays byte-identical.
    With the record the fixed item also books the gather ring (227ae1becd,
    persistent, ``GATHER_RING_ROWS`` rows per rank with expert buffer) --
    the record is measured before the ring.

    rc12e: ``activation_record_mib`` = the measured D activation
    (``D_ACTIVATION_MIB``, maximum of the extend transients); ``None`` per
    entry leaves the reference item standing. ``derive_waves``: the
    overflow waves follow the resolved form -- ``max(Env, ceil(rows per
    step / scratch))`` across the ranks (row OVERFLOW-WAVES,
    ``plan.overflow_waves``); the launcher only sets it if the waves are its
    own profile default, never over a value from --env-d.

    H91b: ``seats`` = D's effective --max-running-requests. If it deviates from the
    reference's seats, the seat-proportional items are rebooked
    (budget) and the card is shifted by the extra allocation; ``None`` leaves
    the computation byte-identical. ``seat_graph_mib`` = measured extra cost of the
    decode CUDA graph per additional seat and rank (card, outside the
    budget); if it is missing, the CARD row states that by name.

    Reads the checkpoint geometry (header, no tensors), the group env
    of D and the measured reference; computes the balance per rank and gives
    back the rows and, if a rank does not fit, the W122 sentence. Since H33
    also the CARD balance (items outside the budget, measured;
    ``card_reference_logs`` empty = :data:`D_CARD_REFERENCE_FNFL2`) with W130.
    """
    import json
    import os

    from flliper.srt.planner import pp_cut as _pp_cut

    n = len(budgets_mib)
    if not _env_true(env_d, "FLLIPER_UNEVEN_MOE_EXPERT_SHARD"):
        return DResidencyPlan(
            lines=(
                "%s FRACTION-SOLVE %s ENTFAELLT: FLLIPER_UNEVEN_MOE_EXPERT_SHARD is in the "
                "D-Env not on -- without the expert cut the local row count "
                "not span+pad and the buffer rule of this computation does not apply."
                % (marker, label),
            ),
            refusal=None,
        )
    terms = _pp_cut.checkpoint_weight_terms(model_path)
    cfg_path = os.path.join(model_path, "config.json")
    if str(model_path).endswith(".gguf"):
        # NF-GGUF G5: the config of a GGUF file is its sibling config.json (server's own rule); a
        # directory resolves exactly as before
        from flliper.srt.server_args import declared_config_path_for

        cfg_path = declared_config_path_for(str(model_path)) or cfg_path
    with open(cfg_path) as fh:
        cfg = json.load(fh)
    text_cfg = cfg.get("text_config") or cfg
    slot_bytes = float(terms.expert_layer_weight_bytes) / int(terms.num_experts)
    dense_repack = dense_repack_outside_pool(env_d)
    ref, why = _reference_for(
        model_path=model_path,
        rank_tp_ratio=rank_tp_ratio,
        reference_logs=reference_logs,
        n_ranks=n,
        n_layers=int(terms.n_layers),
        slot_bytes=slot_bytes,
        dense_repack=dense_repack,
        reference_seats=reference_seats,
    )
    if ref is None:
        return DResidencyPlan(
            lines=("%s FRACTION-SOLVE %s ENTFAELLT: %s." % (marker, label, why),),
            refusal=None,
        )
    # H91b: the seats. The reference items apply to THEIR seat count; a
    # a bs2 boot with the bs1 number would be underpriced by one whole seat and
    # would die at the KV pool or at the card. Rebook BEFORE H64, so that its
    # per_req (items / (seats x D)) follows from the items of the SAME seat count.
    seat_rb: Optional[SeatRebook] = None
    seat_lines: Tuple[str, ...] = ()
    ref_seats = int(ref.max_running)
    if seats is not None and int(seats) != ref_seats:
        seat_rb = seat_rebook(ref, seats=int(seats))
        ref = msgspec.structs.replace(
            ref,
            mamba_mib=seat_rb.mamba_mib,
            spec_mib=seat_rb.spec_mib,
            max_running=int(seats),
        )
        seat_lines = (
            "%s FRACTION-SOLVE %s %s"
            % (marker, label, describe_seat_rebook(seat_rb, source=ref.source)),
        )
    elif seats is not None:
        seat_lines = (
            "%s FRACTION-SOLVE %s D-SITZE (H91b): D runs %d seat(s) like the reference "
            "%s -- their seat-proportional items apply unchanged"
            % (marker, label, int(seats), ref.source),
        )
    # H64: the spec item of the reference applies for ITS verify form. Only if
    # the launcher passes a form (--d-replayssm-spec on), it will be applied to the
    # run rebooked; without them (switch off) the computation stays
    # byte-identical.
    spec_rebook: Optional[ReplaySSMSpecRebook] = None
    spec_lines: Tuple[str, ...] = ()
    act_dtype = str(
        text_cfg.get("dtype")
        or text_cfg.get("torch_dtype")
        or cfg.get("torch_dtype")
        or cfg.get("dtype")
        or "bfloat16"
    )
    if replayssm_spec is not None:
        spec_rebook = replayssm_spec_rebook(
            spec_mib_ref=ref.spec_mib,
            ref_ring_len=ref.replayssm_spec_ring_len,
            form=replayssm_spec,
            text_cfg=text_cfg,
            act_dtype=act_dtype,
        )
        if replayssm_spec.ring_len != ref.replayssm_spec_ring_len:
            ref = msgspec.structs.replace(ref, spec_mib=spec_rebook.spec_mib)
            spec_lines = (
                "%s FRACTION-SOLVE %s %s"
                % (
                    marker,
                    label,
                    describe_spec_rebook(
                        spec_rebook, source=ref.source, form=replayssm_spec
                    ),
                ),
            )
        else:
            spec_lines = (
                "%s FRACTION-SOLVE %s REPLAYSSM-SPEC (H64): D runs with %s, the "
                "Reference %s is measured in the same shape -- its item counts "
                "unveraendert"
                % (marker, label, spec_form_text(replayssm_spec.ring_len), ref.source),
            )
    fixed_lines: Tuple[str, ...] = ()
    if fixed_record_mib is not None:
        if len(fixed_record_mib) != n:
            raise ValueError(
                "D_FIXED_MIB has %d entries, the D group %d ranks"
                % (len(fixed_record_mib), n)
            )
        old = tuple(ref.fixed_mib)
        new = tuple(
            float(v) if v is not None else float(o)
            for v, o in zip(fixed_record_mib, old)
        )
        # rc12e: the gather ring (expert_offload.gather_rows_into, 227ae1becd)
        # is persistent -- GATHER_RING_ROWS rows of every expert tensor per
        # rank with an expert buffer -- and allocated after the posts line the
        # record was read from, so the record does not hold it.
        ring = GATHER_RING_ROWS * slot_bytes / MIB
        rings = tuple(ring if int(scratch_rows[r]) > 0 else 0.0 for r in range(n))
        new = tuple(v + g for v, g in zip(new, rings))
        ref = msgspec.structs.replace(ref, fixed_mib=new)
        fixed_lines = (
            "%s FRACTION-SOLVE %s FEST (rc12c): fixed rank item from the record "
            "D_FIXED_MIB (%s) %s instead of %s from %s"
            % (
                marker,
                label,
                fixed_record_source or "Profil-Record",
                ["%.0f" % x for x in new],
                ["%.0f" % x for x in old],
                ref.source,
            ),
            "%s FRACTION-SOLVE %s GATHER-RING (rc12e): %s MiB je Rang (%d Zeilen x %.3f "
            "MiB, persistent since 227ae1becd, created after the record measurement) -- in "
            "festen Posten oben enthalten"
            % (marker, label, ["%.1f" % x for x in rings], GATHER_RING_ROWS, slot_bytes / MIB),
        )
    if activation_record_mib is not None:
        if len(activation_record_mib) != n:
            raise ValueError(
                "D_ACTIVATION_MIB has %d entries, the D-group %d ranks"
                % (len(activation_record_mib), n)
            )
        old_act = tuple(ref.activation_mib)
        new_act = tuple(
            float(v) if v is not None else float(o)
            for v, o in zip(activation_record_mib, old_act)
        )
        ref = msgspec.structs.replace(ref, activation_mib=new_act)
        fixed_lines = fixed_lines + (
            "%s FRACTION-SOLVE %s ACTIVATION (rc12e): Activation items from the record "
            "D_ACTIVATION_MIB (%s) %s statt %s -- gemessen, Maximum der Extend-Transienten"
            % (
                marker,
                label,
                activation_record_source or "Profil-Record",
                ["%.0f" % x for x in new_act],
                ["%.0f" % x for x in old_act],
            ),
        )
    share = draft_share_embed(env_d)
    staging = int(str(env_d.get(POOL_STAGING_ENV, "")).strip() or POOL_STAGING_DEFAULT)
    vocab = draft_vocab_mib(
        vocab_size=int(text_cfg["vocab_size"]), hidden_size=int(text_cfg["hidden_size"])
    )
    cut_lines: Tuple[str, ...] = ()
    if kv_token_shares is not None and int(kv_dcp_cell_bytes) <= 0:
        kv_dcp_cell_bytes = fa_kv_token_cell_bytes(text_cfg, int(kv_dtype_bytes))

    def _solve(shares, fr=None, rat=None):
        return solve_d_rank_residency(
            budgets_mib=budgets_mib,
            fractions=fractions if fr is None else fr,
            ratios=ratios if rat is None else rat,
            scratch_rows=scratch_rows,
            staging_rows=staging,
            num_experts=int(terms.num_experts),
            pad_rows=1,
            n_layers=int(terms.n_layers),
            slot_bytes=slot_bytes,
            reference=ref,
            vocab_mib=vocab,
            share_embed=share,
            kv_tokens=int(kv_tokens),
            kv_token_shares=shares,
            kv_dcp_cell_bytes=int(kv_dcp_cell_bytes),
        )

    solved_fr: Tuple[float, ...] = ()
    solved_cut: Tuple[int, ...] = ()
    solved_owner: Tuple[int, ...] = ()
    solved_raise: Tuple[int, ...] = ()
    owner_record: Tuple[Tuple[str, object], ...] = ()
    owner_refusal: Optional[str] = None
    _owned, _forced_shares = owned_cut_request(kv_token_shares)
    if _owned:
        # S3f: host share 0, ownership + workers' shares + FR_D solved
        # (M1b: shares forced by 'owned:<vector>', ownership + FR_D solved).
        tp = [int(x) for x in str(rank_tp_ratio).split(",") if x.strip()]
        hosts = [r for r, v in enumerate(tp) if v > 0]
        if len(hosts) != 1:
            raise ValueError(
                "plan_d_residency: 'owned' needs ONE attention host, rank-tp-ratio %s"
                % rank_tp_ratio)
        host = hosts[0]
        verify = replayssm_spec.draft_tokens if replayssm_spec is not None else 1
        ids = int(verify) * int(text_cfg.get("num_experts_per_tok") or 1)
        _kinds = list(text_cfg.get("layer_types") or ())
        fa_layers = (sum(1 for k in _kinds if k == "full_attention") if _kinds else
                     int(text_cfg.get("num_hidden_layers") or 0)
                     // max(1, int(text_cfg.get("full_attention_interval") or 0) or 1))
        base_rat = [int(round(float(x))) for x in ratios]
        def _card_rows(cut_fits):
            # the card's edge per rank, from the same check the plan ends with
            if card_ledger is not None:
                cs = solve_d_card_ledger(fits=cut_fits, ledger=card_ledger)
            else:
                _, cs, _ = _plan_d_card(
                    fits=cut_fits, model_path=model_path, rank_tp_ratio=rank_tp_ratio,
                    card_reference_logs=card_reference_logs, n_layers=int(terms.n_layers),
                    slot_bytes=slot_bytes, vocab_mib=vocab, share_embed=share, label=label,
                    marker=marker, dense_repack=dense_repack, replayssm_spec=replayssm_spec,
                    spec_per_req_mib=(spec_rebook.per_req_mib if spec_rebook is not None
                                      else None),
                    text_cfg=text_cfg, act_dtype=act_dtype, seat_rb=seat_rb,
                    seat_graph_mib=seat_graph_mib, kv_token_cut=True)
            return tuple(int(c.ceiling_max_rows) for c in cs) if cs else None

        _x1_scope = owned_x1_scope()
        _miss_ms = (tuple(float(x) for x in owned_miss_ms) if owned_miss_ms is not None
                    else OWNED_MISS_MS_PER_ROW_SEED)
        _miss_src = (owned_miss_source or "ohne Origin") if owned_miss_ms is not None \
            else OWNED_MISS_MS_SOURCE_SEED
        _miss_rank = (tuple(float(x) for x in owned_miss_ms_rank)
                      if owned_miss_ms_rank is not None
                      and len(owned_miss_ms_rank) == len(base_rat) else None)
        _bs_w, _bs_src = owned_bs_weights()
        _heat_got = (owned_heat_from_records(owned_heat_records,
                                             num_experts=int(terms.num_experts))
                     if owned_heat_records else None)
        _heat = _heat_got[0] if _heat_got is not None else None
        _heat_src = ("%s in %s" % (_heat_got[1], owned_heat_source or "ohne Origin")
                     if _heat_got is not None
                     else "evenly distributed (no heat record of this checkpoint)")
        # S54: the extend's expert copy, priced at each rank's link
        _ext_tok, _ext_rate, _ext_src = owned_extend_form()
        _ext_row_ms = (owned_extend_row_ms(owned_extend_h2d_gbps, int(round(slot_bytes)))
                       if owned_extend_h2d_gbps is not None
                       and len(owned_extend_h2d_gbps) == len(base_rat) else None)
        _ext_ids = int(_ext_tok) * int(text_cfg.get("num_experts_per_tok") or 1)
        _ext_kw = dict(extend_row_ms=_ext_row_ms, extend_ids=_ext_ids,
                       extend_per_round=_ext_rate)
        _miss_rank_link = False
        if _miss_rank is None and _ext_row_ms is not None:
            # S54: no rank record -> the pair split by the measured links
            _miss_rank = owned_miss_rank_from_link(_miss_ms, _ext_row_ms, host)
            owned_miss_rank_source = ("derived from pair %s and card-sample link (S54, no "
                                      "Rang-Record)" % "/".join("%g" % x for x in _miss_ms))
            _miss_rank_link = True
        _x1_pooled = False
        if _x1_scope == "sync" and _miss_rank is None:
            # S54r (review 19.10.): sync weighs the slowest rank of the round,
            # so it needs a price PER CARD (rank record or card-probe link).
            # Without either both 3080s carry one pooled worker price and sync
            # moves the misses (and the KV cut) onto the x4 card -- the 29.09.
            # ``round`` metal loss (ENTSCHEIDUNGEN-0927 29.09.). This
            # solve then holds x1 per worker (``workers``), named.
            _x1_scope = "workers"
            _x1_pooled = True
        _base_mode = owned_base_mode()
        _stated_base = list(base_rat)
        _base_lines: Tuple[str, ...] = ()
        if _base_mode == "derive" and _forced_shares is None:
            try:
                _ob = derive_owned_base(
                    lambda rat, sh: _solve(sh, None, rat), base_rat, host,
                    num_experts=int(terms.num_experts), n_layers=int(terms.n_layers),
                    ids_per_step=ids, miss_ms=_miss_ms, miss_ms_rank=_miss_rank,
                    card_rows=_card_rows, fa_layers=fa_layers, rows_per_round=int(verify),
                    bs_weights=_bs_w, heat=_heat, **_ext_kw)
            except ValueError as exc:
                # no Form A with an edge on every rank: the stated vector
                # stays the base, named -- a planner gap never stops a boot
                _ob = None
                _base_lines = (
                    "%s FRACTION-SOLVE %s D-EIGENTUM BASIS (01.10.): keine Form A mit Kante "
                    "derivable on every rank (%s) -- base stays --rank-moe-ratio %s"
                    % (marker, label, exc, ",".join(str(x) for x in base_rat)),
                )
            if _ob is not None:
                base_rat = list(_ob.ratios)
                _base_lines = (
                    "%s FRACTION-SOLVE %s D-EIGENTUM BASIS (01.10., planner instead of hand): form A "
                    "derived --rank-moe-ratio %s (seed %s, only starting point) -- round weighted "
                    "%.2f ms (seed %.2f), T_r per bs %s; %d rounds, %d candidates, %d budget-"
                    "Solutions; cost per row %s; bs-mix %s (%s); routing %s"
                    % (marker, label, ",".join(str(x) for x in _ob.ratios),
                       ",".join(str(x) for x in _ob.seed), _ob.objective_ms,
                       _ob.seed_objective_ms,
                       " ".join("bs%d %s" % (b, ["%.2f" % x for x in ms])
                                for b, ms in _ob.round_ms_by_bs),
                       _ob.iterations, _ob.candidates, _ob.solves,
                       ("je Rang %s (%s)" % (["%.3f" % x for x in _miss_rank],
                                             owned_miss_rank_source or "ohne Origin"))
                       if _miss_rank is not None else "%s (%s)" % (
                           "/".join("%g" % x for x in _miss_ms), _miss_src),
                       (" ".join("bs%d %.3f" % (b, w) for b, w in _bs_w) if _bs_w else "nur bs1"),
                       _bs_src, _heat_src),
                )
        _lim = owned_form_limits(env_d, text_cfg=text_cfg, terms=terms, seats=seats,
                                 kv_tokens=int(kv_tokens), rank_tp_ratio=rank_tp_ratio,
                                 n_ranks=len(base_rat))

        def _owned_from(b, lim=None):
            return solve_owned_cut(
                lambda rat, sh: _solve(sh, None, rat), b, host,
                num_experts=int(terms.num_experts), n_layers=int(terms.n_layers),
                ids_per_step=ids, miss_ms=_miss_ms, card_rows=_card_rows, fa_layers=fa_layers,
                rows_per_round=int(verify), forced_shares=_forced_shares,
                x1_scope=_x1_scope, bs_weights=_bs_w, miss_ms_rank=_miss_rank, heat=_heat,
                switch_gain=OWNED_SWITCH_GAIN, **_ext_kw, **(_lim if lim is None else lim))

        sol = _owned_from(base_rat)
        if tuple(int(x) for x in base_rat) != tuple(int(x) for x in _stated_base):
            # 01.10. (y6n): the derived base wins only when its
            # FINAL form beats the stated base's final form by more than
            # OWNED_SWITCH_GAIN of the weighted round -- otherwise the
            # profile's vector stays (y6n: derive 157,151,180 ended at 134.60
            # ms against 127.15 from 183,137,168)
            sol_st = _owned_from(_stated_base)
            if sol_st.feasible and (not sol.feasible or sol.objective_ms > sol_st.objective_ms
                                    * (1.0 - OWNED_SWITCH_GAIN)):
                _base_lines = _base_lines + (
                    "%s FRACTION-SOLVE %s D-EIGENTUM BASIS (01.10.): the derived basis %s "
                    "ends at %s ms against %.2f ms from --rank-moe-ratio %s (threshold %.0f %%) "
                    "-- Basis bleibt die gesetzte"
                    % (marker, label, ",".join(str(x) for x in base_rat),
                       "%.2f" % sol.objective_ms if sol.feasible else "keiner tragbaren Form",
                       sol_st.objective_ms, ",".join(str(x) for x in _stated_base),
                       100.0 * OWNED_SWITCH_GAIN),
                )
                sol = sol_st
                base_rat = list(_stated_base)
        _wave_lines: Tuple[str, ...] = ()
        _form_a_waves = None
        if (not sol.feasible and _forced_shares is None and derive_waves and seats is not None
                and str(env_d.get(POOL_GRAPH_MODE_ENV, "")).strip().lower() == "pool"
                and replayssm_spec is not None and text_cfg.get("num_experts_per_tok")):
            # nfblock 1022: the wave cap of the guard is the line's cap -- but where the waves are the launcher's own default (derive_waves) the D
            # group runs the waves its FORM needs (OVERFLOW-WAVES below, max(Env, ceil(rows per step / scratch))).  Form A at the stated vector
            # already needs those waves; a cut that needs no more than Form A is not slower in waves than what would run without it.  So when no
            # cut form holds the Env cap, the search runs once more at Form A's own waves (never above them).  NF on 2 x 3090: Env 2, Form A 6.
            _fa = _solve(None)
            _form_a_waves = max(
                pool_overflow_waves(env_d),
                max(pool_step_waves_needed(
                    need_rows=pool_step_rows_needed(
                        seats=int(seats), verify_tokens=int(verify),
                        top_k=int(text_cfg.get("num_experts_per_tok")),
                        local_experts=f.local_experts, resident_rows=f.resident_rows),
                    scratch_rows=int(f.scratch_rows)) for f in _fa))
            if _form_a_waves > int(_lim.get("waves_cap", 1)):
                _lim_fa = dict(_lim, waves_cap=int(_form_a_waves))
                sol_fa = _owned_from(base_rat, _lim_fa)
                _wave_lines = (
                    "%s FRACTION-SOLVE %s D-OWNERSHIP WAVES (nfblock 1022): no cut form holds the Env waves %d (%d candidates, %d at the "
                    "hard limits); %s=%s is the launcher default, D runs the waves of its form -- Form A needs %d (max over the ranks "
                    "ceil(min(Ids, E-R) / Scratch) at %d seats): newly searched with at most %d waves -> %s"
                    % (marker, label, int(_lim.get("waves_cap", 1)), sol.candidates, sol.guard_refused,
                       POOL_OVERFLOW_WAVES_ENV, env_d.get(POOL_OVERFLOW_WAVES_ENV, "-"), int(_form_a_waves), int(seats),
                       int(_form_a_waves),
                       ("%d tragbar" % sol_fa.feasible) if sol_fa.feasible else
                       ("no viable shape (%d candidates, %d at the hard limits)"
                        % (sol_fa.candidates, sol_fa.guard_refused))),
                )
                if sol_fa.feasible:
                    sol = sol_fa
                    _lim = _lim_fa
        owner_record = (
            ("base_ratios", list(sol.base_ratios)),
            ("base_round_ms", [round(x, 3) for x in sol.base_round_ms]),
            ("ratios", list(sol.ratios)),
            ("cut", list(sol.cut)),
            ("fractions", [round(x, 4) for x in sol.fractions]),
            ("round_ms", [round(x, 3) for x in sol.round_ms]),
            ("miss_ms_per_row", list(_miss_ms)),
            ("miss_ms_source", _miss_src),
            ("attn_ms_per_row", list(OWNED_ATTN_MS_PER_ROW_SEED)),
            ("attn_floor_ms", OWNED_ATTN_FLOOR_MS_SEED),
            ("lse_ms_per_layer", OWNED_LSE_MS_PER_LAYER_SEED),
            ("attn_source", OWNED_ATTN_SOURCE_SEED),
            ("fa_layers", fa_layers),
            ("ids_per_step", ids),
            ("candidates", sol.candidates),
            ("feasible", sol.feasible),
            ("solves", sol.solves),
            ("elapsed_s", sol.elapsed_s),
            ("forced_shares", list(_forced_shares) if _forced_shares else None),
            ("x1_ok", sol.x1_ok),
            ("x1_scope", _x1_scope),
            ("x1_pooled_fallback", _x1_pooled),
            ("target_over_form_a_ms", round(max(sol.round_ms) - max(sol.base_round_ms), 3)
             if sol.round_ms else None),
            ("kv_tokens", int(kv_tokens)),
            ("base_mode", _base_mode),
            ("stated_ratios", _stated_base),
            ("miss_ms_per_rank", list(_miss_rank) if _miss_rank is not None else None),
            ("miss_ms_rank_source", owned_miss_rank_source if _miss_rank is not None else None),
            ("bs_weights", [list(x) for x in sol.bs_weights] or None),
            ("round_ms_by_bs", [[b, [round(x, 3) for x in ms]] for b, ms in sol.round_ms_by_bs]),
            ("base_round_ms_by_bs",
             [[b, [round(x, 3) for x in ms]] for b, ms in sol.base_round_ms_by_bs]),
            ("objective_ms", round(sol.objective_ms, 3)),
            ("routing", _heat_src),
            ("base_objective_ms", round(sol.base_objective_ms, 3)),
            ("limits", dict(sol.guard) or None),
            ("limits_refused", sol.guard_refused),
            ("stayed_on_base", sol.stayed),
            ("scratch_raise", list(sol.scratch_raise) or None),
            ("extend_ms", [round(x, 2) for x in sol.extend_ms] or None),
            ("base_extend_ms", [round(x, 2) for x in sol.base_extend_ms] or None),
            ("extend_per_round", sol.extend_per_round),
            ("extend_ids", _ext_ids if _ext_row_ms is not None else None),
            ("extend_row_ms", [round(x, 4) for x in _ext_row_ms] if _ext_row_ms else None),
            ("extend_source", "%s; Link %s" % (_ext_src, owned_extend_source or "-")),
        )
        if sol.feasible:
            ratios = [float(x) for x in sol.ratios]
            solved_owner = tuple(sol.ratios)
            solved_raise = tuple(sol.scratch_raise)
            solved_fr = tuple(sol.fractions)
            kv_token_shares = tuple(sol.cut)
            solved_cut = tuple(sol.cut)
            cut_lines = (
                "%s FRACTION-SOLVE %s D-EIGENTUM (#239 S3f): --rank-moe-ratio %s -> %s, "
                "KV token cut %s/%d (host 0), FR_D %s at the edge -- miss time "
                "bs1 je Rang %s ms (Form A %s), max %.2f gegen %.2f; x1-Regel: %s; "
                "%d candidates (ownership free in both directions, also workers below "
                "itself, in %der steps), %d bearable, %d budget solutions in %.1f s; "
                "Cost per row %s ms (%s), "
                "%d ids per step, evenly distributed (named); Attention+LSE per rank "
                "(%d FA-Layer, %s); %d Token KV Pflicht"
                % (marker, label, ",".join(str(x) for x in sol.base_ratios),
                   ",".join(str(x) for x in sol.ratios), list(sol.cut), KV_TOKEN_SHARE_GRID,
                   ["%.3f" % x for x in sol.fractions],
                   ["%.2f" % x for x in sol.round_ms], ["%.2f" % x for x in sol.base_round_ms],
                   max(sol.round_ms), max(sol.base_round_ms),
                   (("synchronous round (max over ALL ranks) and extend copy not over "
                     "Form A (%s=sync, S54)" % OWNED_X1_ENV)
                    if sol.x1_ok and _x1_scope == "sync" else
                    "no worker over form A" if sol.x1_ok else
                    ("reported, not enforced (%s=round: the round decides)" % OWNED_X1_ENV
                     if _x1_scope == "round" else
                     ("VERFEHLT (%s=sync: no portable form holds the round of Form A, "
                      "the best round is chosen)" % OWNED_X1_ENV)
                     if _x1_scope == "sync" and not _forced_shares else
                     "VIOLATED (cut forced, measurement arm M1b)")) + (
                       " -- Schnitt ERZWUNGEN %s" % list(_forced_shares) if _forced_shares
                       else ""),
                   sol.candidates, OWNED_RATIO_STEP, sol.feasible, sol.solves,
                   sol.elapsed_s,
                   "/".join("%g" % x for x in _miss_ms),
                   _miss_src, ids, fa_layers, OWNED_ATTN_SOURCE_SEED,
                   int(kv_tokens)),
            )
            cut_lines = _base_lines + _wave_lines + cut_lines
            cut_lines = cut_lines + (
                ("%s FRACTION-SOLVE %s D-EIGENTUM EXTEND-KOPIE (S54): experts copy per D-Extend "
                 "(%d new tokens, %d ids, %.4f extends per decode round, %s) per rank %s ms "
                 "(Form A %s), max %.1f against %.1f; link per row %s ms (%s)"
                 % (marker, label, _ext_tok, _ext_ids, sol.extend_per_round, _ext_src,
                    ["%.1f" % x for x in sol.extend_ms], ["%.1f" % x for x in sol.base_extend_ms],
                    max(sol.extend_ms), max(sol.base_extend_ms),
                    ["%.4f" % x for x in _ext_row_ms], owned_extend_source or "ohne Origin")
                 + ("; Mishit cost per rank without rank record derived from pair x link: %s ms"
                    % ["%.4f" % x for x in _miss_rank] if _miss_rank_link else ""),)
                if sol.extend_ms else
                ("%s FRACTION-SOLVE %s D-EIGENTUM EXTEND-KOPIE (S54): OFF -- %s"
                 % (marker, label,
                    "no measured H2D link per D-rank (card probe)" if _ext_row_ms is None
                    else "FLLIPER_PDFLIP_OWNED_EXTEND_PER_ROUND=0"),))
            if _x1_pooled:
                cut_lines = cut_lines + (
                    "%s FRACTION-SOLVE %s D-EIGENTUM X1 (S54r): %s=sync requires miss-"
                    "Cost PER CARD (rank record or card-probe link); if both are missing, the "
                    "Cost is the pair %s -- this solve holds x1 per worker (workers): "
                    "a pooled worker price pushed the misses under round/sync onto the "
                    "x4-Karte (29.09.)"
                    % (marker, label, OWNED_X1_ENV, "/".join("%g" % x for x in _miss_ms)),)
            if sol.guard or sol.stayed:
                _g = dict(sol.guard)
                cut_lines = cut_lines + (
                    "%s FRACTION-SOLVE %s D-EIGENTUM LIMITS (01.10., y6n): %s%s"
                    % (marker, label,
                       ("Pool step + wave floor at %d seats, at most %d waves, "
                        "top KV stage +%d token (stage row %.1f MiB) hard in the solve -- "
                        "%d Kandidaten rejected%s" % (
                            _g.get("seats", 0), _g.get("waves", 0), _g.get("stage_tokens", 0),
                            _g.get("stage_row_bytes", 0) / MIB, sol.guard_refused,
                            ("; scratch per rank +%s (rows from resident to scratch, FR_D above "
                             "schon damit)" % list(sol.scratch_raise))
                            if sol.scratch_raise else ""))
                       if _g else "ohne harte Grenzen",
                       ("; ownership stays %s: best other form %.2f ms against %.2f (< %.0f %%)"
                        % (",".join(str(x) for x in sol.ratios), sol.best_other_objective_ms,
                           sol.objective_ms, 100.0 * OWNED_SWITCH_GAIN)) if sol.stayed else ""),
                )
            if sol.bs_weights:
                cut_lines = cut_lines + (
                    "%s FRACTION-SOLVE %s D-EIGENTUM T_r JE BS (01.10.): %s -- Form A %s; "
                    "Round weighted %.2f ms (form A %.2f)%s, x1 at bs %s"
                    % (marker, label,
                       " ".join("bs%d %s" % (b, ["%.2f" % x for x in ms])
                                for b, ms in sol.round_ms_by_bs),
                       " ".join("bs%d %s" % (b, ["%.2f" % x for x in ms])
                                for b, ms in sol.base_round_ms_by_bs),
                       sol.objective_ms, sol.base_objective_ms,
                       (" inkl. Extend-Anteil %.2f ms (Form A %.2f, S54)"
                        % (sol.extend_per_round * max(sol.extend_ms),
                           sol.extend_per_round * max(sol.base_extend_ms))
                        if sol.extend_ms else ""),
                       ",".join(str(b) for b in OWNED_X1_BS)),
                )
            if max(sol.round_ms) > max(sol.base_round_ms) + 1e-9:
                # The x1 rule holds per worker, but the min-max
                # objective ends above Form A -- named, so the record keeps it
                cut_lines = cut_lines + (
                    "%s FRACTION-SOLVE %s D-EIGENTUM (#239 S3f) ZIELFORM max T_r %.2f > "
                    "Form A max %.2f: +%.2f ms per round bs1 (rank %d, misprediction cost %s); "
                    "the best shape of the whole search space (%d candidates, ownership "
                    "in both directions) -- none holds x1 and form A at the same time"
                    % (marker, label, max(sol.round_ms), max(sol.base_round_ms),
                       max(sol.round_ms) - max(sol.base_round_ms),
                       sol.round_ms.index(max(sol.round_ms)), _miss_src, sol.candidates),
                )
        else:
            owner_refusal = (
                "%s (%s): D-EIGENTUM (#239 S3f) -- no portable form with host share 0: "
                "%d candidates (ownership around %s free in %der-steps, worker shares in "
                "%der-steps), none with edge on each rank and without extra misses "
                "of a worker against form A (%s ms)"
                % (marker, label, sol.candidates, ",".join(str(x) for x in sol.base_ratios),
                   OWNED_RATIO_STEP, OWNED_SHARE_STEP,
                   ["%.2f" % x for x in sol.base_round_ms])
                + (" -- %d of them rejected at the hard limits (%s)"
                   % (sol.guard_refused, dict(sol.guard)) if sol.guard_refused else ""))
            # the derived base is printed even when no cut form carries
            cut_lines = _base_lines + _wave_lines
            kv_token_shares = None
            if _forced_shares is None:
                # nfblock 1022: the owned solve CHOOSES between Form A (the host holds the KV, no token cut) and the cut forms; a cut form is taken
                # only when it carries and keeps x1 against Form A.  When none does, Form A is the answer -- not a refusal: the D group then runs
                # Form A (exactly what --force ran) and Form A is judged by the same checks as every uncut D (W122 / W130 / pool step below, each
                # with its own refusal).  NF on 4 x 3090: every expert of every worker is resident in Form A (miss time 0.00 ms), so every cut can
                # only add worker misses and x1 refused all 4.48 M candidates -- the best form was refused as "D-BUDGET".  A forced cut
                # ('owned:<vector>', the measurement arm M1b) keeps the refusal: there the cut itself is the order.
                cut_lines = cut_lines + (
                    "%s FRACTION-SOLVE %s D-OWNERSHIP (#239 S3f) FORM A STAYS (nfblock 1022): no cut form carries and holds x1 (%s) -- "
                    "der Host haelt den KV, kein Token-Schnitt, --rank-moe-ratio bleibt %s; Form A wird unten wie jede D-Form ohne Schnitt "
                    "checked (W122/W130/pool step)"
                    % (marker, label, owner_refusal.split(": D-EIGENTUM (#239 S3f) -- ", 1)[-1],
                       ",".join("%g" % float(x) for x in ratios)),
                )
                owner_record = owner_record + (("form_a_kept", True),)
                owner_refusal = None
    if isinstance(kv_token_shares, str):
        if kv_token_shares not in (KV_TOKEN_CUT_MAXMIN, KV_TOKEN_CUT_JOINT):
            raise ValueError(
                "plan_d_residency: KV token cut %r is neither %r, %r, %r nor a ratio vector"
                % (kv_token_shares, KV_TOKEN_CUT_MAXMIN, KV_TOKEN_CUT_JOINT, KV_TOKEN_CUT_OWNED)
            )
        joint = kv_token_shares == KV_TOKEN_CUT_JOINT
        if joint:
            cut, low, solved_fr, edge = solve_joint_cut(_solve, fractions, n)
        else:
            cut, low = solve_kv_token_shares(_solve, n)
        cut_lines = (
            "%s FRACTION-SOLVE %s KV-TOKEN-SCHNITT (#239 %s): shares %s/%d per rank "
            "(max-min %s, smallest %.3f; full-attention KV %d B/token, %d token)"
            % (marker, label, "S2b" if joint else "S2", list(cut), KV_TOKEN_SHARE_GRID,
               "of the resident expert share per card at the edge" if joint
               else "of the relative row ceiling ceiling/buffer",
               low, int(kv_dcp_cell_bytes), int(kv_tokens)),
        )
        kv_token_shares = cut
        solved_cut = tuple(cut)
        if joint:
            cut_lines = cut_lines + (
                "%s FRACTION-SOLVE %s FR-D (#239 S2b): the planner sets FR_D %s at the "
                "edge per rank (run %s) -- resident %s of %s experts, "
                "Decke %s Zeilen%s"
                % (marker, label, ["%.3f" % x for x in solved_fr],
                   ["%.3f" % float(x) for x in fractions],
                   [max(0, min(f.ceiling_max_rows - f.scratch_rows, f.local_experts - 2))
                    for f in edge],
                   [f.local_experts for f in edge],
                   [f.ceiling_max_rows for f in edge],
                   "" if all(f.ceiling_fraction is not None for f in edge) else
                   " -- NO edge on rank %s, there the run FR stays (W122)"
                   % [f.rank for f in edge if f.ceiling_fraction is None]),
            )
    fits = _solve(kv_token_shares, solved_fr or None)
    if kv_token_shares is not None:
        dcp_note = (
            " KV share (#239): token cut of the full-attention KV (%d B/token) per rank "
            "%s, the host rest of the cell stays on the host."
            % (
                int(kv_dcp_cell_bytes),
                ["%.3f" % f.kv_token_share for f in fits],
            )
        )
    elif _env_true(env_d, "FLLIPER_UNEVEN_DCP"):
        dcp_note = (
            " KV-Anteil: FLLIPER_UNEVEN_DCP ist an, der Token-Schnitt je Rang ist hier NICHT "
            "modeled -- each rank is priced with the full context (upper bound of the "
            "KV-Postens)."
        )
    else:
        dcp_note = " KV share: no uneven DCP, each rank holds the full context."
    head = (
        "%s FRACTION-SOLVE %s (Pufferregel, H8): Budget je Rang %s MiB, %d Layer x "
        "%.3f MiB/row, %d experts after --rank-moe-ratio %s + 1 pad row, scratch "
        "%s, Staging %d, Draft vocabulary %s (%s=%s, %.0f MiB), %d token KV required, "
        "fixed rank items measured in %s (%s, %s=%s) -> CAP per rank %s "
        "(gegeben: %s)%s"
        % (
            marker,
            label,
            [int(b) for b in budgets_mib],
            int(terms.n_layers),
            slot_bytes / MIB,
            int(terms.num_experts),
            ",".join("%g" % r for r in ratios),
            [int(s) for s in scratch_rows],
            staging,
            "GETEILT" if share else "EIGEN",
            DRAFT_SHARE_EMBED_ENV,
            "1" if share else "0",
            vocab,
            int(kv_tokens),
            ref.source,
            h39_state_text(ref.dense_repack_outside_pool),
            DENSE_REPACK_OUTSIDE_POOL_ENV,
            "1" if dense_repack else "0",
            [
                "KEINE" if f.ceiling_fraction is None else "%.3f" % f.ceiling_fraction
                for f in fits
            ],
            ["%.3f" % f.fraction for f in fits],
            dcp_note,
        )
    )
    lines = (head,) + cut_lines + seat_lines + spec_lines + fixed_lines + tuple(
        "%s FRACTION-SOLVE %s %s" % (marker, label, describe_rank(f)) for f in fits
    )
    waves = pool_overflow_waves(env_d)
    pool_mode = str(env_d.get(POOL_GRAPH_MODE_ENV, "")).strip().lower() == "pool"
    verify_tokens = replayssm_spec.draft_tokens if replayssm_spec is not None else None
    top_k = text_cfg.get("num_experts_per_tok")
    derived_waves: Optional[int] = None
    if derive_waves and seats is not None and pool_mode and verify_tokens and top_k:
        # rc12e: the scratch follows the booked budget (d_scratch_cap), so the
        # waves a bs-max step needs follow the scratch -- ceil(rows / scratch)
        # on the rank that needs most, never below the waves already set.
        per_rank = [
            (
                f.rank,
                pool_step_rows_needed(
                    seats=int(seats), verify_tokens=int(verify_tokens), top_k=int(top_k),
                    local_experts=f.local_experts, resident_rows=f.resident_rows,
                ),
                int(f.scratch_rows),
            )
            for f in fits
        ]
        r_max, need_max, scratch_max = max(
            per_rank,
            key=lambda t: pool_step_waves_needed(need_rows=t[1], scratch_rows=t[2]),
        )
        need_w = pool_step_waves_needed(need_rows=need_max, scratch_rows=scratch_max)
        derived_waves = max(waves, need_w)
        lines = lines + (
            "%s FRACTION-SOLVE %s OVERFLOW-WAVES rang%d: rows %d / scratch %d -> %d "
            "(%s: Env %d, derived from the resolved form at %d seat(s))"
            % (marker, label, r_max, need_max, scratch_max, derived_waves,
               POOL_OVERFLOW_WAVES_ENV, waves, int(seats)),
        )
        waves = derived_waves
    step_lines, step_refusal = pool_step_rows_check(
        fits,
        seats=seats,
        verify_tokens=verify_tokens,
        top_k=top_k,
        pool_mode=pool_mode,
        marker=marker,
        label=label,
        waves=waves,
    )
    lines = lines + step_lines
    if card_ledger is not None:
        cards = solve_d_card_ledger(fits=fits, ledger=card_ledger)
        card_lines = (
            "%s KARTE %s (rc12c, from the budget terms %s): free at the worst-case-"
            "Peak = total - carve - sleeping - awake - items, against the floor; "
            "'wach' is the measured remainder against the BOOKED shape, never against the "
            "Budget -- same balance as the budget row, from the card's perspective"
            % (marker, label, card_ledger.source),
        ) + tuple(
            "%s KARTE %s %s" % (marker, label, describe_card_ledger(c, f, card_ledger))
            for c, f in zip(cards, fits)
        )
        bad = [c for c in cards if c.headroom_mib < c.near_oom_mib]
        card_refusal = (
            "%s (%s): the card does not carry the booked shape -- %s (ledger %s)"
            % (
                CARD_REFUSAL_CODE,
                label,
                "; ".join(
                    "rang%d free %.0f < Floor %.0f MiB, edge <= %d rows"
                    % (c.rank, c.headroom_mib, c.near_oom_mib, c.ceiling_max_rows)
                    for c in bad
                ),
                card_ledger.source,
            )
            if bad
            else None
        )
        refusals = [
            t for t in (refusal_text(fits, label=label), card_refusal, step_refusal,
                        owner_refusal) if t
        ]
        return DResidencyPlan(
            lines=lines + card_lines,
            refusal="; ".join(refusals) if refusals else None,
            fits=fits,
            card_fits=cards,
            overflow_waves=derived_waves,
            solved_fractions=solved_fr,
            kv_token_cut=solved_cut,
            solved_owner_ratio=solved_owner,
            owner_record=owner_record,
            owned_scratch_raise=solved_raise,
        )
    card_lines, cards, card_refusal = _plan_d_card(
        fits=fits,
        model_path=model_path,
        rank_tp_ratio=rank_tp_ratio,
        card_reference_logs=card_reference_logs,
        n_layers=int(terms.n_layers),
        slot_bytes=slot_bytes,
        vocab_mib=vocab,
        share_embed=share,
        label=label,
        marker=marker,
        dense_repack=dense_repack,
        replayssm_spec=replayssm_spec,
        spec_per_req_mib=(
            spec_rebook.per_req_mib if spec_rebook is not None else None
        ),
        text_cfg=text_cfg,
        act_dtype=act_dtype,
        seat_rb=seat_rb,
        seat_graph_mib=seat_graph_mib,
        kv_token_cut=kv_token_shares is not None,
    )
    refusals = [
        t for t in (refusal_text(fits, label=label), card_refusal, step_refusal,
                    owner_refusal) if t
    ]
    return DResidencyPlan(
        lines=lines + card_lines,
        refusal="; ".join(refusals) if refusals else None,
        fits=fits,
        card_fits=cards,
        overflow_waves=derived_waves,
        solved_fractions=solved_fr,
        kv_token_cut=solved_cut,
        solved_owner_ratio=solved_owner,
        owner_record=owner_record,
        owned_scratch_raise=solved_raise,
    )


def _seat_card_shift(
    rb: SeatRebook,
    *,
    card_ring_len: Optional[int],
    replayssm_spec: Optional[ReplaySSMSpecForm],
    spec_per_req_mib: Optional[Sequence[float]],
    text_cfg: Optional[Mapping[str, object]],
    act_dtype: Optional[str],
    seat_graph_mib: Optional[Sequence[float]],
    source: str,
    marker: str,
    label: str,
) -> Tuple[Tuple[float, ...], Tuple[str, ...]]:
    """H91b: by how much the card gets TIGHTER per rank (negative) because D runs
    more seats than the card reference: Mamba slots (allocation = items),
    verify allocation in the shape of the card reference (``(Sitze+1)`` rows,
    as ``MambaPool`` builds it) and -- only if passed measured -- the
    decode graph per additional seat."""
    n = len(rb.mamba_mib)
    extra = rb.seats - rb.ref_seats
    mamba = [rb.mamba_mib[r] - rb.mamba_ref_mib[r] for r in range(n)]
    how = ""
    if replayssm_spec is not None and spec_per_req_mib is not None and text_cfg is not None:
        a_seats = replayssm_spec_alloc_mib(
            per_req_mib=spec_per_req_mib,
            ring_len=card_ring_len,
            form=msgspec.structs.replace(replayssm_spec, max_running=rb.seats),
            text_cfg=text_cfg,
            act_dtype=act_dtype,
        )
        a_ref = replayssm_spec_alloc_mib(
            per_req_mib=spec_per_req_mib,
            ring_len=card_ring_len,
            form=msgspec.structs.replace(replayssm_spec, max_running=rb.ref_seats),
            text_cfg=text_cfg,
            act_dtype=act_dtype,
        )
        spec = [a - b for a, b in zip(a_seats, a_ref)]
        how = "Verify allocation in the shape of the card reference (%s)" % spec_form_text(card_ring_len)
    else:
        spec = [rb.spec_mib[r] - rb.spec_ref_mib[r] for r in range(n)]
        how = "Verify allocation ~ spec items (no verify shape passed; upper limit)"
    graph = [0.0] * n
    if seat_graph_mib is not None and len(seat_graph_mib) in (1, n):
        vals = list(seat_graph_mib) * (n if len(seat_graph_mib) == 1 else 1)
        graph = [float(v) * extra for v in vals]
        graph_text = "Decode-Graph per seat %s MiB MEASURED passed on" % [float(v) for v in vals]
    else:
        graph_text = (
            "Decode graph of the additional seat NICHT GEBUCHT (--d-seat-graph-mib "
            "missing: the graph pool overhead of bs%d is only measurable on the metal) -- "
            "this CARD row is thereby an UPPER BOUND" % rb.seats
        )
    shift = tuple(round(-(mamba[r] + spec[r] + graph[r]), 1) for r in range(n))
    line = (
        "%s KARTE %s D-SITZE (H91b): D runs %d Sitz(e), card reference %s with %d -> "
        "Mamba-Slots %s MiB, %s %s MiB, Graph %s MiB => Kopfraum/Decode-frei je Rang "
        "%s MiB -- GERECHNET; %s"
        % (
            marker,
            label,
            rb.seats,
            source,
            rb.ref_seats,
            ["%+.1f" % x for x in mamba],
            how,
            ["%+.1f" % x for x in spec],
            ["%+.1f" % x for x in graph],
            ["%+.1f" % x for x in shift],
            graph_text,
        ),
    )
    return shift, line


def _card_reference_for(
    *,
    model_path: str,
    rank_tp_ratio: str,
    card_reference_logs: str,
    n_ranks: int,
    n_layers: int,
    slot_bytes: float,
    dense_repack: bool = DENSE_REPACK_OUTSIDE_POOL_DEFAULT,
) -> Tuple[Optional[DCardReference], str]:
    """The card reference for THIS form and THIS tree state (H50), or
    ``(None, why_not)``."""
    import os

    model = os.path.basename(os.path.normpath(model_path))
    paths = [p.strip() for p in str(card_reference_logs or "").split(",") if p.strip()]
    if paths:
        boots = []
        for p in paths:
            with open(p, errors="replace") as fh:
                boots.append((os.path.basename(p), fh.read()))
        ref = d_card_reference_from_logs(
            boots,
            n_ranks=n_ranks,
            n_layers=n_layers,
            slot_bytes=slot_bytes,
            model=model,
            rank_tp_ratio=rank_tp_ratio,
        )
        if ref.dense_repack_outside_pool != bool(dense_repack):
            return None, _h39_mismatch_text(
                ref.source, ref.dense_repack_outside_pool, dense_repack,
                "--d-card-reference-logs",
            )
        return ref, ""
    ref = D_CARD_REFERENCE_FNFL2
    for cand in D_CARD_REFERENCES:
        if cand.dense_repack_outside_pool == bool(dense_repack):
            ref = cand
            break
    if (
        (ref.model != model and not _same_footprint(model_path, ref.model))
        or ref.rank_tp_ratio != rank_tp_ratio
        or len(ref.headroom0_mib) != n_ranks
        or ref.dense_repack_outside_pool != bool(dense_repack)
    ):
        if (ref.model == model or _same_footprint(model_path, ref.model)) and ref.dense_repack_outside_pool == bool(dense_repack):
            borrowed = role_borrow_reference(ref, n_ranks, rank_tp_ratio)
            if borrowed is not None:
                return borrowed, ""
        return None, (
            "the built-in card reference (%s) applies for %s with --rank-tp-ratio %s "
            "on %d ranks (%s), this boot runs %s with %s on %d (%s); the "
            "Items outside the budget per --d-card-reference-logs <D.log,...> "
            "measure from boots of THIS shape (PDFLIP-GRAPH-POOL or [vram-peak] + #1027)"
            % (
                ref.source,
                ref.model,
                ref.rank_tp_ratio,
                len(ref.headroom0_mib),
                h39_state_text(ref.dense_repack_outside_pool),
                model,
                rank_tp_ratio,
                n_ranks,
                h39_state_text(bool(dense_repack)),
            )
        )
    return ref, ""


def card_kv_cut_shift(
    ref: DCardReference, fits: Sequence[DRankResidency]
) -> Tuple[Optional[Tuple[float, ...]], str]:
    """#239: the card shift per rank under the token cut, MiB:
    ``ref_tokens x ref_cell_r - kv_tokens_r x kv_cell_r`` (positive = freed
    KV). Exact from both geometries, not estimated from the share:
    what stays on the host (QSA key, the non-FA part of the
    cell) cancels out. ``(None, warum)`` (None, why), if the reference does not
    name its KV -- then the card stays, named."""
    n = len(fits)
    if int(ref.kv_tokens) <= 0 or len(ref.kv_cell_bytes) != n:
        return None, (
            "ENTFAELLT -- the card reference %s does not name its KV (token %d, cells %s); "
            "the card stays the form-A measurement, the host gets NO credit"
            % (ref.source, int(ref.kv_tokens), list(ref.kv_cell_bytes)))
    shift = []
    parts = []
    for fit in fits:
        r = fit.rank
        ref_mib = float(ref.kv_tokens) * float(ref.kv_cell_bytes[r]) / MIB
        run_mib = float(fit.kv_tokens) * float(fit.kv_cell_bytes) / MIB
        shift.append(round(ref_mib - run_mib, 1))
        parts.append("rang%d %d x %d B = %.0f -> %d x %d B = %.0f MiB (%+.0f)" % (
            r, int(ref.kv_tokens), int(ref.kv_cell_bytes[r]), ref_mib, int(fit.kv_tokens),
            int(fit.kv_cell_bytes), run_mib, ref_mib - run_mib))
    return tuple(shift), (
        "Referenz %s ist Form A (Host-KV im gemessenen Kopfraum); Kopfraum/Decode-frei je "
        "rank around reference KV - KV of this boot shifted: %s -- COMPUTED from both "
        "Geometrien" % (ref.source, "; ".join(parts)))


def _plan_d_card(
    *,
    fits: Sequence[DRankResidency],
    model_path: str,
    rank_tp_ratio: str,
    card_reference_logs: str,
    n_layers: int,
    slot_bytes: float,
    vocab_mib: float,
    share_embed: bool,
    label: str,
    marker: str,
    dense_repack: bool = DENSE_REPACK_OUTSIDE_POOL_DEFAULT,
    replayssm_spec: Optional[ReplaySSMSpecForm] = None,
    spec_per_req_mib: Optional[Sequence[float]] = None,
    text_cfg: Optional[Mapping[str, object]] = None,
    act_dtype: Optional[str] = None,
    seat_rb: Optional[SeatRebook] = None,
    seat_graph_mib: Optional[Sequence[float]] = None,
    kv_token_cut: bool = False,
) -> Tuple[Tuple[str, ...], Tuple[DCardFit, ...], Optional[str]]:
    """H33: the card balance next to the budget balance. An unreadable reference
    is not refused, it is named (like H8); refusal only happens from a
    COMPUTED balance.

    ``kv_token_cut``: the reference is a form-A measurement, its headroom
    carries the KV of the host. Under the token cut, each
    card shifts exactly by (reference-KV - KV of this boot) = ref_tokens x ref_cell_r -
    kv_tokens x kv_cell_r (:func:`card_kv_cut_shift`): the host gets the
    given-up full-attention KV credited, the workers carry their own."""
    from flliper.srt.managers.corridor_guard import (
        NEAR_OOM_MIB,
        corridor_band_floor_mib,
    )

    try:
        ref, why = _card_reference_for(
            model_path=model_path,
            rank_tp_ratio=rank_tp_ratio,
            card_reference_logs=card_reference_logs,
            n_ranks=len(fits),
            n_layers=n_layers,
            slot_bytes=slot_bytes,
            dense_repack=dense_repack,
        )
    except (OSError, ValueError) as exc:
        ref, why = None, "%s: %s" % (type(exc).__name__, exc)
    if ref is None:
        return (
            ("%s KARTE %s ENTFAELLT: %s." % (marker, label, why),),
            (),
            None,
        )
    # H64: the card reference measures the verify allocation of ITS shape at the peak
    # with it. If D runs a different one (--d-replayssm-spec), the headroom is shifted by the
    # difference shifted -- COMPUTED, from the state per request of the rank
    # (spec_per_req_mib, derived from the measured reference item).
    shift_line: Tuple[str, ...] = ()
    if (
        replayssm_spec is not None
        and spec_per_req_mib is not None
        and text_cfg is not None
        and ref.replayssm_spec_ring_len != replayssm_spec.ring_len
    ):
        a_ref = replayssm_spec_alloc_mib(
            per_req_mib=spec_per_req_mib,
            ring_len=ref.replayssm_spec_ring_len,
            form=replayssm_spec,
            text_cfg=text_cfg,
            act_dtype=act_dtype,
        )
        a_run = replayssm_spec_alloc_mib(
            per_req_mib=spec_per_req_mib,
            ring_len=replayssm_spec.ring_len,
            form=replayssm_spec,
            text_cfg=text_cfg,
            act_dtype=act_dtype,
        )
        shift = tuple(round(a - b, 1) for a, b in zip(a_ref, a_run))
        ref = msgspec.structs.replace(
            ref,
            headroom0_mib=tuple(
                round(h + s, 1) for h, s in zip(ref.headroom0_mib, shift)
            ),
            # the peak of the reference carries the verify allocation of its shape;
            # lowered by the difference, so that 'headroom = cap - peak -
            # privat_frei' stays true in print (describe_card).
            peak_mib=tuple(
                round(pk - s, 1) for pk, s in zip(ref.peak_mib, shift)
            ),
            free_decode0_mib=tuple(
                None if f is None else round(f + s, 1)
                for f, s in zip(ref.free_decode0_mib, shift)
            ),
        )
        shift_line = (
            "%s KARTE %s REPLAYSSM-SPEC (H64): Reference %s measured with %s, D "
            "faehrt mit %s -> Verify-Allokation je Rang %s MiB, Kopfraum und "
            "Decode-free moved by %s MiB -- COMPUTED, not measured"
            % (
                marker,
                label,
                ref.source,
                spec_form_text(ref.replayssm_spec_ring_len),
                spec_form_text(replayssm_spec.ring_len),
                ["%.1f -> %.1f" % (a, b) for a, b in zip(a_ref, a_run)],
                ["%+.1f" % s for s in shift],
            ),
        )
    seat_line: Tuple[str, ...] = ()
    if seat_rb is not None:
        seat_shift, seat_line = _seat_card_shift(
            seat_rb,
            card_ring_len=ref.replayssm_spec_ring_len,
            replayssm_spec=replayssm_spec,
            spec_per_req_mib=spec_per_req_mib,
            text_cfg=text_cfg,
            act_dtype=act_dtype,
            seat_graph_mib=seat_graph_mib,
            source=ref.source,
            marker=marker,
            label=label,
        )
        ref = msgspec.structs.replace(
            ref,
            headroom0_mib=tuple(
                round(h + s, 1) for h, s in zip(ref.headroom0_mib, seat_shift)
            ),
            peak_mib=tuple(round(pk - s, 1) for pk, s in zip(ref.peak_mib, seat_shift)),
            free_decode0_mib=tuple(
                None if f is None else round(f + s, 1)
                for f, s in zip(ref.free_decode0_mib, seat_shift)
            ),
        )
        shift_line = shift_line + seat_line
    kv_shift, kv_line = card_kv_cut_shift(ref, fits)
    # S0: without a cut the cells still move -- a Form A worker of the
    # pre-S0 card reference held QSA keys this boot does not build.
    kv_moved = kv_shift is not None and any(abs(s) >= 0.05 for s in kv_shift)
    if kv_token_cut or kv_moved:
        if kv_shift is not None:
            ref = msgspec.structs.replace(
                ref,
                headroom0_mib=tuple(
                    round(h + s, 1) for h, s in zip(ref.headroom0_mib, kv_shift)
                ),
                peak_mib=tuple(round(pk - s, 1) for pk, s in zip(ref.peak_mib, kv_shift)),
                free_decode0_mib=tuple(
                    None if f is None else round(f + s, 1)
                    for f, s in zip(ref.free_decode0_mib, kv_shift)
                ),
            )
        shift_line = shift_line + ("%s KARTE %s %s: %s" % (
            marker, label, "KV-SCHNITT (#239)" if kv_token_cut else "KV-ZELLE (#239 S0)",
            kv_line),)
    floor = float(corridor_band_floor_mib())
    cards = solve_d_card(
        fits=fits,
        reference=ref,
        vocab_mib=vocab_mib,
        share_embed=share_embed,
        near_oom_mib=float(NEAR_OOM_MIB),
        band_floor_mib=floor,
    )
    edges = [
        scratch_edge(
            local_experts=f.local_experts,
            fraction=f.fraction,
            max_rows=min(f.ceiling_max_rows, c.ceiling_max_rows),
        )
        for f, c in zip(fits, cards)
    ]
    head = (
        "%s KARTE %s (H33, Posten ausserhalb des Budgets GEMESSEN): Kopfraum je Rang "
        "= cap - peak - privat_frei at the binding measurement point of %s (cap = card free + "
        "reserved, peak = allocator peak since pools, privat_frei = free blocks "
        "private graph-/tag pools, unreachable for empty_cache; %s), shifted "
        "around the buffer bytes of this boot; limit near-OOM %d MiB "
        "(corridor_guard.NEAR_OOM_MIB, stopper in each phase), decode against the "
        "Band-Floor %d MiB (finding) -> KARTEN-DECKE per rank %s, BUDGET-DECKE %s "
        "(given: %s) | EDGE at given f (min budget, card): rows %s = "
        "SCRATCH <= %s (gegeben: %s)"
        % (
            marker,
            label,
            ref.source,
            h39_state_text(ref.dense_repack_outside_pool),
            NEAR_OOM_MIB,
            floor,
            [
                "KEINE" if c.ceiling_fraction is None else "%.3f" % c.ceiling_fraction
                for c in cards
            ],
            [
                "KEINE" if f.ceiling_fraction is None else "%.3f" % f.ceiling_fraction
                for f in fits
            ],
            ["%.3f" % f.fraction for f in fits],
            [e[0] for e in edges],
            ["KEINE" if e[1] is None else e[1] for e in edges],
            [int(f.scratch_rows) for f in fits],
        )
    )
    lines = (head,) + tuple(
        "%s KARTE %s %s" % (marker, label, describe_card(c, ref)) for c in cards
    ) + shift_line
    return lines, cards, card_refusal_text(cards, ref, label=label)
