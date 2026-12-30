# SPDX-License-Identifier: Apache-2.0
"""formhp-planer-1026: the profile planner's proposal for FORM B (formhp: one attention host + expert peers + CPU tier).

Form B was missing from the profile planner (``rigdash/profile_planer.FORM_BACKEND`` knew single / tp / flip / dual), and
the Form B profile carried hand values (``tools/profiles/profconv/nf-nvfp4-b.env``). This module RECOMPUTES every Form B
word from four inputs and nothing else:

* the card inventory: NVML total MiB per card and the reserve per card (VRAM rule 24.10.: the whole card minus
  the user reserve; the per-card OOM step reserve is a second, named input, never applied to every card);
* the model geometry: read by the boot plan itself (``formhp_construct.solve_boot_plan``: expert bytes per layer, dense
  FP8 set, embed/head, drafter, vision from the checkpoint headers; GDN state per seat from ``config.json`` through
  ``formhp_gdn_state``; the KV cell);
* the goals: seats (``--max-running-requests``), the KV top stage (``--max-total-tokens``), the KV start stage, the
  prefill chunk, the drafter, the vision mode;
* the measured per-lookup costs of the three tiers (``cost_lookup_host/peer/cpu_us`` of a boot's ``FORMHP-SWAP-TUNE`` line):
  they price what a KV stage costs in expert lookups (a stage's pages displace host slots to the CPU tier).

The proposal is a PLANNER CALCULATION (the same solve every Form B rank runs at boot, ``FORMHP-PLAN``), not a launcher
dry run. Every flag carries its source kind (measured / geometry / seed / rule / goal / input) and a rationale; every plan
post carries its ``FORMHP-PLAN post`` line. ``NOT_READ_BY_FORM_B`` names the words the Form B profile still carries that
no Form B rank reads.

Fremdprojekte: none adopted -- the computation is the boot plan of this tree (``formhp_plan.solve_form_hp``) called with the
planner's inputs; the anchor-pool formula is ``planner/weg1_host_sizing`` (#1035).
"""

from __future__ import annotations

import math
import re
import types
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SCHEMA = "flliper.server.formhp/1"
FORM = "formhp"
VERDICT_ART = "Planner calculation (Form B boot plan)"
_MIB = float(1 << 20)
_GIB = float(1 << 30)

#: Words the Form B profile (nf-nvfp4-b.env, inherited from nf-nvfp4-d.env) still carries that NO Form B rank reads, each with
#: the code that proves it. The planner never emits them; a profile that still carries them carries dead words.
NOT_READ_BY_FORM_B: Tuple[Tuple[str, str], ...] = (
    ("--rank-moe-ratio", "formhp_construct.tier_module_scope: no Form A expert-index shard inside a tier module "
                         "(already dropped from nf-nvfp4-b.env, formhp-int19-1026)"),
    ("--rank-moe-resident-fraction", "layers/moe/resident_fraction.py: under FLLIPER_FORMHP every rank answers 1.0 "
                                     "(already dropped from nf-nvfp4-b.env)"),
    ("FLLIPER_MOE_RESIDENT_EXPERT_FRACTION (NF_FR_D)", "resident_fraction.py: overridden to 1.0 under FLLIPER_FORMHP"),
    ("FLLIPER_MOE_SCRATCH_SLOTS (NF_SCRATCH_D)", "expert offload staging slots; Form B builds no expert offload "
                                                "(tier_module_scope: 'no expert offload')"),
    ("FLLIPER_UNEVEN_MOE_EXPERT_SHARD", "tier_module_scope: the Form A expert-index shard is off inside a tier module"),
    ("--env-p / --extra-p / --pp-* / NF_FR_P / --p-bs", "Form B has no P group (--d-only, formhp_launch "
                                                       "flip_arming_violations)"),
    ("--x-ceiling-tokens / --wake-credit-reference-logs", "front/flip knobs; Form B has no front and no flip"),
)


@dataclass(frozen=True)
class FormhpCard:
    """One card of the inventory: the NVML total and what the user keeps free on it."""

    name: str
    total_mib: int
    user_reserve_mib: int = 0  # the user's own reserve (games, other people): the floor, never lowered by the planner
    oom_step_reserve_mib: int = 0  # the per-card OOM step (VRAM rule 24.10.), raised only on the card that crashed


@dataclass(frozen=True)
class FormhpGoals:
    seats: int = 6
    kv_top_tokens: int = 524288
    kv_stage_tokens: int = 65536  # step of the elastic KV ladder
    kv_start_tokens: Optional[int] = None  # None = the runtime's default first stage (4096, doubling to the step)
    small_start: bool = True  # formhp-statecache-1029: the default ladder starts at 4096 (FLLIPER_FORMHP_KV_SMALLSTART)
    statecache: bool = True  # formhp-statecache-1029: GDN snapshots/anchors in host RAM (FLLIPER_FORMHP_STATECACHE)
    prefill_chunk_tokens: int = 16384
    drafter: str = "dflash2"
    draft_tokens: int = 8
    vision: str = "lease"  # lease | resident | off
    radix_cache: bool = True


@dataclass(frozen=True)
class CostLookups:
    """Measured microseconds per expert lookup on each tier (``FORMHP-SWAP-TUNE`` cost_lookup_*_us)."""

    host_us: Optional[float] = None
    peer_us: Optional[float] = None
    cpu_us: Optional[float] = None
    source: str = "none"

    @property
    def measured(self) -> bool:
        return None not in (self.host_us, self.peer_us, self.cpu_us)


_TUNE_RE = re.compile(r"cost_lookup_(host|peer|cpu)_us=([0-9.eE+-]+)\(measured\)")


def costs_from_logs(paths: Iterable[str]) -> CostLookups:
    """The LAST ``FORMHP-SWAP-TUNE`` line of the given boot logs whose three costs are all measured (streamed, never
    slurped). ``CostLookups()`` (source 'none') when no such line exists."""
    import os

    got: Optional[CostLookups] = None
    for path in paths:
        try:
            fh = open(path, "rb")
        except OSError:
            continue
        with fh:
            for raw in fh:
                if b"FORMHP-SWAP-TUNE" not in raw:
                    continue
                vals = dict(_TUNE_RE.findall(raw.decode("utf-8", "replace")))
                if len(vals) == 3:
                    got = CostLookups(float(vals["host"]), float(vals["peer"]), float(vals["cpu"]),
                                      f"FORMHP-SWAP-TUNE {os.path.basename(path)}")
    return got or CostLookups()


def host_rank(cards: Sequence[FormhpCard]) -> int:
    """The attention host = the card with the most usable VRAM (total - reserves); ties keep the lower index."""
    usable = [c.total_mib - c.user_reserve_mib - c.oom_step_reserve_mib for c in cards]
    return max(range(len(cards)), key=lambda i: (usable[i], -i))


def _default_ladder(goals: FormhpGoals) -> List[int]:
    from flliper.srt.formhp_kv_elastic import default_stage_list

    out = default_stage_list(int(goals.kv_top_tokens), small_start=bool(goals.small_start),
                             step=int(goals.kv_stage_tokens))
    if not out or out[-1] != int(goals.kv_top_tokens):
        out.append(int(goals.kv_top_tokens))
    return out


def kv_start_tokens(goals: FormhpGoals) -> int:
    """The planner's KV start stage (the KV the plan books; every byte above it is an expert slot until the demand
    needs it): the goal, else the runtime's default first stage (FLLIPER_FORMHP_KV_STAGE_TOKENS "": 4096 with the small
    start, else one stage step)."""
    start = int(goals.kv_start_tokens) if goals.kv_start_tokens else int(_default_ladder(goals)[0])
    if not 0 < start <= int(goals.kv_top_tokens):
        raise ValueError(f"KV start stage {start} outside (0, top {goals.kv_top_tokens}]")
    return start


def kv_ladder(goals: FormhpGoals) -> List[int]:
    """Start stage, then one stage step at a time, up to the top (the top is always the last stage). Without a start
    goal: the runtime's default ladder (4096, 8192, 16384, 32768, then the step)."""
    step, top, start = int(goals.kv_stage_tokens), int(goals.kv_top_tokens), kv_start_tokens(goals)
    if step <= 0:
        raise ValueError(f"KV ladder: step {step} tokens")
    if not goals.kv_start_tokens:
        return _default_ladder(goals)
    out = list(range(start, top + 1, step))
    if out[-1] != top:
        out.append(top)
    return out


def hicache_mamba_host_mib(pool_slots: int, seats: int, slot_bytes: int) -> int:
    """#1035 anchor pool on the host, the formula of ``planner/weg1_host_sizing``: (device slots + seats + 1 + 2 x device
    slots) x one slot, rounded up to whole MiB. The device slots are the GDN post's pool (``GdnStatePost.pool_slots``)."""
    if slot_bytes <= 0:
        return 0
    return int(math.ceil((3 * int(pool_slots) + int(seats) + 1) * int(slot_bytes) / _MIB))


def stage_lookup_cost_us(slots_displaced: int, *, layers: int, experts: int, rows: int, top_k: int,
                         costs: CostLookups) -> Optional[float]:
    """Microseconds per decode round that ``slots_displaced`` host slots cost once they sit in the CPU tier, at UNIFORM
    heat (the boot's heat prior is not an input of the planner): every slot is one expert in every layer and takes
    rows x top_k / experts lookups per layer per round; each now costs cpu - host. None without measured costs."""
    if not costs.measured:
        return None
    per_slot = int(layers) * int(rows) * int(top_k) / max(1, int(experts))
    return float(slots_displaced) * per_slot * (float(costs.cpu_us) - float(costs.host_us))


def _flag(flag: str, value: Any, kind: str, why: str) -> Dict[str, Any]:
    return {"flag": flag, "value": value, "source": kind, "rationale": why}


def _server_args_ns(goals: FormhpGoals) -> Any:
    spec = goals.drafter.lower() not in ("", "none", "off")
    return types.SimpleNamespace(
        max_running_requests=int(goals.seats), chunked_prefill_size=int(goals.prefill_chunk_tokens),
        mamba_track_interval=256, disable_radix_cache=not goals.radix_cache,
        speculative_algorithm="DFLASH" if goals.drafter == "dflash2" else ("NEXTN" if spec else None),
        speculative_num_draft_tokens=int(goals.draft_tokens) if spec else 0,
        max_speculative_num_draft_tokens=int(goals.draft_tokens) if spec else 0,
        enable_linear_replayssm_spec=True, linear_replayssm_cache_len=16, enable_mamba_extra_buffer=lambda: True,
        disable_overlap_schedule=False, enable_hierarchical_cache=True, hicache_write_policy="write_back",
        mamba_anchor_ack_release=None)


def propose_formhp(cards: Sequence[FormhpCard], model_dir: str, goals: FormhpGoals = FormhpGoals(),
                   costs: CostLookups = CostLookups(), *, gdn_cfg: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The Form B proposal: flags with sources, the boot plan (slots per card, every post with its source), the KV
    ladder priced in lookups, and the words Form B does not read."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_model_switches
    from flliper.srt import formhp_gdn_state as G
    from flliper.srt import formhp_rows as fr
    from flliper.srt.formhp_plan import post_source_lines

    if len(cards) != 3:
        raise ValueError(f"Form B plans 1 host + 2 peers (BootInputs is a 3-card plan); got {len(cards)} cards")
    h = host_rank(cards)
    if h != 0:
        raise ValueError(f"the attention host must be rank 0: card {h} ({cards[h].name}) has the most usable VRAM -- "
                         "order the inventory host first (CUDA_VISIBLE_DEVICES / NVML order)")
    if goals.vision not in ("lease", "resident", "off"):
        raise ValueError(f"vision {goals.vision!r}: lease | resident | off")
    start = kv_start_tokens(goals)
    ladder = kv_ladder(goals)
    sa = _server_args_ns(goals)
    gdn = G.post_from_server_args(sa, model_dir, int(goals.kv_top_tokens), cfg=gdn_cfg,
                                  statecache=bool(goals.statecache))
    reserve = tuple(int(c.user_reserve_mib) + int(c.oom_step_reserve_mib) for c in cards)
    inp = fc.BootInputs(
        budgets_mib=tuple(int(c.total_mib) for c in cards), card_names=tuple(c.name for c in cards),
        drafter=goals.drafter, model_dir=model_dir, user_reserve_mib=reserve, context_tokens=start,
        prefill_chunk_tokens=int(goals.prefill_chunk_tokens), gdn=gdn,
        vision_built=goals.vision == "resident", vision_lease=goals.vision == "lease",
        ring_seats=(sa.max_running_requests, sa.speculative_num_draft_tokens),  # formhp-ringplan-1110: the goals' seats x draft rows
        # formhp-ladder3080b-1110 (B1): the 3080 decode graph ladder of these goals, with the host's profile (--cuda-graph-bs-decode = formhp_rows.seat_ladder)
        peer_ladder_rungs=fc.peer_ladder_rungs_for(types.SimpleNamespace(**{**vars(sa), "cuda_graph_bs_decode": list(fr.seat_ladder(int(goals.seats)))})),
    )
    with formhp_model_switches.published(model_dir):      # what this model starts with where that is not the code's default
        boot = fc.solve_boot_plan(inp)
    plan = boot.plan
    geom = inp.geometry
    rows = int(goals.seats) * max(1, int(goals.draft_tokens))
    top_k = 10
    slot_gib = geom.slot_gib
    kv_cell = int(plan.posts.kv_bytes_per_token)
    stage_slots = [int(math.ceil((s - start) * kv_cell / _GIB / slot_gib)) if s > start else 0 for s in ladder]
    stages = [{"tokens": s, "host_slots_displaced": n,
               "lookup_cost_us_per_round": stage_lookup_cost_us(n, layers=geom.num_layers, experts=geom.num_experts,
                                                                rows=rows, top_k=top_k, costs=costs)}
              for s, n in zip(ladder, stage_slots)]
    gdn_post = boot.gdn_post
    # #1035: the L2 anchor pool backs every DEVICE id of the GDN pool -- with FORMHP-STATECACHE too (review Q1 SOLL-7):
    # the tree's states sit on the host-RAM ids of the device pool and need the same L2 backup when they leave it
    pool_slots = int(gdn_post.pool_slots) if gdn_post is not None else 0
    slot_bytes = int(gdn_post.geometry.slot_bytes) if gdn_post is not None else 0
    roles = ",".join("host" if i == h else "worker" for i in range(len(cards)))
    tp = ",".join("1" if i == h else "0" for i in range(len(cards)))
    flags = [
        _flag("--rank-role", roles, "geometry", f"card {h} ({cards[h].name}) has the most usable VRAM: it is the attention "
              "host, the others are expert peers (rank_role: the host owns every head and dense weight)"),
        _flag("--rank-tp-ratio", tp, "geometry", "the host holds the whole dense side; peers hold no dense share "
              "(rank_role.form_a_dense_is_unsharded)"),
        _flag("--rank-user-reserve-mib", ",".join(str(r) for r in reserve), "input",
              "per card: user reserve " + ",".join(str(c.user_reserve_mib) for c in cards) + " + OOM step reserve "
              + ",".join(str(c.oom_step_reserve_mib) for c in cards) + " (VRAM rule 24.10.: only the crashing card steps)"),
        _flag("--max-running-requests", int(goals.seats), "goal", "seats"),
        _flag("--cuda-graph-bs-decode", " ".join(str(i) for i in range(1, int(goals.seats) + 1)), "goal",
              "one decode graph per seat count"),
        _flag("--max-total-tokens", int(goals.kv_top_tokens), "goal", "the KV top stage (all seats together)"),
        _flag("FLLIPER_FORMHP_KV_STAGE_TOKENS", ",".join(str(s) for s in ladder), "goal",
              f"elastic KV ladder{' from 4096 doubling to' if goals.small_start and not goals.kv_start_tokens else ' in'} "
              f"{goals.kv_stage_tokens}-token steps; the plan books the first stage {ladder[0]}"),
        _flag("--chunked-prefill-size", int(goals.prefill_chunk_tokens), "goal",
              "launcher-built for Form B (formhp_launch.prefill_chunk_tokens); the plan books its transient"),
        _flag("--hicache-mamba-host-mib", hicache_mamba_host_mib(pool_slots, int(goals.seats), slot_bytes),
              "geometry" if gdn_post is not None else "seed",
              f"#1035 anchor pool (3 x {pool_slots} device GDN slots + {goals.seats} seats + 1) x "
              f"{slot_bytes / _MIB:.2f} MiB per slot (formhp_gdn_state)" if gdn_post is not None
              else "no GDN geometry (config unreadable): the runtime derives it from the device pool (0)"),
    ]
    free_after = []
    for i, c in enumerate(plan.cards):
        left = plan.expert_gib[i] - plan.slots[i] * slot_gib
        free_after.append(round((left + plan.posts.corridor_gib) * 1024.0))
    return {
        "schema": SCHEMA, "form": FORM, "art": VERDICT_ART,
        "flags": flags,
        "argv": [f["flag"] for f in flags if not f["flag"].startswith("FLLIPER_")],
        "env": {f["flag"]: str(f["value"]) for f in flags if f["flag"].startswith("FLLIPER_")},
        "plan": {
            "slots": {"host": plan.slots[0], "peer1": plan.slots[1], "peer2": plan.slots[2],
                      "cpu": geom.num_experts - sum(plan.slots)},
            "kv_start_tokens": int(plan.posts.context_tokens),
            "planned_free_mib": free_after,
            "post_lines": post_source_lines(plan.posts),
            "plan_lines": fc.plan_lines(boot),
        },
        "kv_stages": stages,
        "costs": {"host_us": costs.host_us, "peer_us": costs.peer_us, "cpu_us": costs.cpu_us, "source": costs.source},
        "not_read_by_form_b": [{"word": w, "proof": p} for w, p in NOT_READ_BY_FORM_B],
    }


def proposal_env_lines(p: Mapping[str, Any]) -> List[str]:
    """The proposal as golden-friendly text: one line per flag and per plan post (``test_formhp_planer_golden_1026``)."""
    out = [f"{f['flag']} = {f['value']}  [{f['source']}]" for f in p["flags"]]
    out.append("slots " + " ".join(f"{k}={v}" for k, v in p["plan"]["slots"].items()))
    out += list(p["plan"]["post_lines"])
    return out
