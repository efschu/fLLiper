# SPDX-License-Identifier: Apache-2.0
"""Form B ("host + peers + RAM tier") launcher mode: gates, argv words, group env, planner hook (WP10).

Design: (section 1 E1/D1, section 5 table row
"launcher/planner", WP10). The code prefix is ``formhp_`` (host + peers) and the CLI spelling
``--formhp``; "Form B" is only the user-facing name, because ``FormBPlan`` (28.09., KV-only ranks) is a
different thing.

WHAT THE MODE IS
----------------
ONE group (all cards, rank0 = the card with the most VRAM = the attention host, the other cards =
expert peers), NO group P, NO front, NO flip (the decision E1: SCHEDULER_RULES R1-R11 do not apply to
NF in this layout), KV entirely on the host (no DCP token cut). It reuses the launcher's ``--d-only``
machinery (one group, no front, ``PROFILE_D_ONLY``), because that is the nearest existing single-group
path; ``apply_formhp`` turns ``--d-only`` on, refuses everything that would arm the flip/scheduler side,
and publishes the Form B switches into group D's env. Everything here is pure (no NVML, no CUDA, no
process start) so the argv/env/refusals can be pinned on a CPU box.

DEFAULTS (the 25.10. decision on configuration C2, and 30.10. formhp-densebf16-1030: dense + head
in checkpoint precision instead of C2's FP8)
  drafter      DFlash2 (incoai/Qwen3.8-Flash-Next-DFlash2, 0.6B BF16); ``mtp`` is selectable at LAUNCH
               (not at runtime): NEXTN with the MTP that ships inside the checkpoint.
  dense quant  bf16 (formhp-densebf16-1030):
               the dense set as the checkpoint ships it. Measurement switches: ``fp8`` = online FP8
               (E4M3 per channel) of the BF16 dense set (the pre-1030 default, configuration C2); ``int8g32``
               (formhp-int8g32-1030, measurement only) = INT8 + one bf16 scale per 32 weights, W8A16 on GPTQ-Marlin.
  head quant   follows the dense switch when unnamed (BF16 lm_head by default); named, it is independent of the dense switch
               (fp8 | bf16 | int8g32, any pair -- formhp-int8g32-1030 decoupled them so head and dense measure apart).
  KLD report   on: a measurement boot (dense/head pair not bf16/bf16) REPORTS KL / top-1 against the BF16 reference (tool:
               WP8, ``tools/formhp_kld_gate.py``, branch wip/formhp-c-1025). It is a REPORT, never a boot
               refusal.
The switches become ``FLLIPER_FORMHP*`` env in group D (``formhp_env``); their consumers are WP3/WP8/WP11
(not merged at the time of writing) -- the registry entries in ``environ.py`` document that.

WHAT IS STILL A STUB (named, not hidden)
  * ``planner_hook``: ``flliper.srt.formhp_plan.solve_form_hp`` (WP1, branch wip/formhp-a-1025). Absent ->
    the hook returns status "gap" with the missing name; present -> status "present" and the launcher
    says it does not consume it yet (WP10b: call it when its signature is merged).
  * ``runtime_gaps``: WP1/WP2/WP3/WP11 modules. A REAL boot with any missing is refused by name (nothing
    could serve the layout); ``--dry-run`` prints the same list and goes on.
  * the launcher still reads the carried P-cut inputs of ``nf-nvfp4-d.env`` on its D-only path; they are
    inert (P never starts). Removing them needs a launcher dry run on the rig inventory (WP10b).
"""

from __future__ import annotations

import importlib.util
import os
import shlex
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

DRAFTERS = ("dflash2", "mtp")
#: the launcher's --pdflip-vision values (pdflip/launcher.py VISION_*), spelled here so this module stays import-light
VISION_OFF = "off"
VISION_RESIDENT = "resident"
VISION_TRANSIENT = "transient"
#: formhp-vision-1026: the line naming Form B's vision default for an unset --pdflip-vision
VISION_DEFAULT_MARKER = "FORMHP-VISION-DEFAULT"
#: group-D env defaults of a Form B boot WITH the tower (an explicit --env-d value wins). H125d: 3D mrope only on an
#: extend that holds image positions; decode and text extends keep the 1D rotary over mrope row 0 (pos + delta), so the
#: text path and the captured host windows stay what the text-only boots measured.
VISION_ENV_DEFAULTS: Dict[str, str] = {"FLLIPER_PDFLIP_ENABLE_MROPE_IMAGE_EXTENT_ONLY": "1"}
#: formhp-vision-lease-1026: the processor's pixel ceiling of a Form B boot that serves images (resident or leased): 4 MP
#: (4194304 px, ~2048x2048; the choice given to the desk 26.10., decided: cap, downscale aspect-preserving, never refuse).
#: It bounds the ViT encode's work memory on the host (~0.48 GiB at 4 MP instead of ~1.93 GiB at the processor's own 16.7 MP).
#: Published as group-D env default; an explicit --env-d value OR a process-env value (the profile's _form line) wins.
IMAGE_MAX_PIXELS_ENV = "FLLIPER_MM_IMAGE_MAX_PIXELS"
IMAGE_MAX_PIXELS_DEFAULT = 4194304
#: formhp-vision-lease-1026: the group-D switch of a lease boot (``formhp_vision.VISION_LEASE_ENV``, spelled here to stay light)
VISION_LEASE_ENV = "FLLIPER_FORMHP_VISION"
VISION_LEASE = "lease"
#: formhp-int8g32-1030: ``int8g32`` = INT8 + one bf16 scale per 32 weights, W8A16 on GPTQ-Marlin -- a MEASUREMENT value;
#: the defaults are bf16 / "follows dense"
#: (formhp-densebf16-1030: dense + head in checkpoint precision; fp8 is a measurement switch like int8g32)
DENSE_QUANTS = ("fp8", "bf16", "int8g32")
HEAD_QUANTS = ("fp8", "bf16", "int8g32")
#: formhp-sharedhc-1030: shared experts + HC mixers ``bf16`` (default) whatever the dense switch
#: says, or ``follow`` (part of the --formhp-dense-quant set: the pre-1030 layout, kill switch / measurement arm)
SHARED_HC_QUANTS = ("bf16", "follow")
#: formhp-a16-1030 (dense W8A16 in decode AND prefill): ``a16`` (default) | ``a8`` (the pre-1030 W8A8 lane
#: above 16 rows; kill switch / measurement arm)
DENSE_PREFILL_ACTS = ("a16", "a8")
ONOFF = ("on", "off")

PROFILE_NAME = "nf-nvfp4-b"
#: the DFlash2 drafter (incoai/Qwen3.8-Flash-Next-DFlash2, Apache-2.0) where neither the profile nor the start names its folder
DFLASH2_DRAFT_DIR = os.environ.get("FLLIPER_MODELS_DIR", "/models") + "/Qwen3.8-Flash-Next-DFlash2-incoai"
KLD_TOOL = "tools/formhp_kld_gate.py"

#: launcher flags that arm the flip / front / SCHEDULER_RULES side (all of them are meaningless without a
#: front and a P group, and the Form B layout has neither)
FLIP_ARMING_FLAGS = (
    "--x-mode", "--x-curves", "--x-ceiling-tokens", "--tp-prefill-max-tokens", "--wake-credit-reference-logs",
    "--dual-layout", "--dual-share",
)
#: env names (process env or --env-d) that arm the same side: SCHEDULER_RULES timers/thresholds (R3, R10),
#: the front's kick/off-path switches and the P group's queue knobs
FLIP_ARMING_ENV = (
    "FLLIPER_PDFLIP_HALF_X_FRAC", "FLLIPER_PDFLIP_HALF_FLIP_S", "FLLIPER_PDFLIP_CTL_KICK_ARRIVAL",
    "FLLIPER_PDFLIP_CTL_KICK_AFTER_FLIP", "FLLIPER_PDFLIP_DC_OFF_PATH", "FLLIPER_PDFLIP_P_QUEUE_AHEAD",
    "FLLIPER_PDFLIP_P_BURST_ASSEMBLY_MS", "FLLIPER_PDFLIP_P_CHUNKED_PREFILL_TOKENS",
    "FLLIPER_PDFLIP_WAKE_DEFER_BELOW_MIB",
)

#: modules the Form B runtime path needs, by work package (design section 6); a real boot is refused while one is missing
RUNTIME_MODULES: Tuple[Tuple[str, str], ...] = (
    ("flliper.srt.formhp_plan", "WP1 solve_form_hp (planner posts)"),
    ("flliper.srt.formhp_placement", "WP2 heat prior + placement builder"),
    ("flliper.srt.layers.moe.formhp_tier_map", "WP3 tier map + classify"),
    ("flliper.srt.formhp_worker_forward", "WP11 flag-driven worker forward"),
    ("flliper.srt.formhp_construct", "WP11b construction: boot plan, arenas, runtimes, lockstep swaps"),
    ("flliper.srt.layers.moe.formhp_control", "WP11b lockstep tier-table publication"),
    ("flliper.srt.layers.moe.formhp_transport", "WP11b exchange transports (fabric / barlink BAR1)"),
    ("flliper.srt.layers.moe.formhp_exchange", "WP4 exchange v2"),
    ("flliper.srt.layers.moe.formhp_door", "WP6 spin-door protocol"),
    ("flliper.srt.layers.moe.formhp_swaps", "WP12 swap executor"),
    ("flliper.srt.layers.moe.formhp_cold_waves", "WP9 prefill cold-wave planner"),
    ("flliper.srt.layers.moe.formhp_cpu_tier", "WP5 AVX2 CPU tier (per-CCD pools)"),
    ("flliper.srt.formhp_detach", "formhp-t peer detach (peers serve the exchange, host scheduler a world of one)"),
    ("flliper.srt.formhp_graph_window", "formhp-v WP15 captured host window (device-only window program, round counter in VRAM)"),
    ("flliper.srt.formhp_graph_wiring", "formhp-v WP15 GPU-visible door + graph runtime wiring (named eager fall-back)"),
    ("flliper.srt.layers.moe.formhp_graph_ops", "formhp-v WP15 CUDA kernel library loader (put / wait / door kernels)"),
)


class FormHpRefused(ValueError):
    """A Form B launch refused BY NAME (the launcher re-raises it as PdFlipLaunchRefused)."""


@dataclass(frozen=True)
class FormHpOptions:
    drafter: str = "dflash2"
    dense_quant: str = "bf16"
    head_quant: str = "bf16"
    shared_hc_quant: str = "bf16"
    dense_prefill_act: str = "a16"
    kld_report: bool = True
    draft_path: str = ""
    model_path: str = ""
    heat_prior: str = ""
    #: ``--pdflip-vision`` of the launch. formhp-vision-lease-1026: Form B's default is ``transient`` = the LEASED tower
    #: (``apply_formhp`` sets it for an unset flag, line ``FORMHP-VISION-DEFAULT``): nothing resident, the plan books no
    #: tower and no ViT post; per image request the host borrows rows of its own expert arena for the tower
    #: (``pdflip.vision_victim_formhp``; group-D env ``FLLIPER_FORMHP_VISION=lease``, model ``language_model_only``).
    #: ``resident`` (stated) = formhp-vision-1026: the tower built on the HOST, its post booked there. ``off`` (stated) =
    #: ``--no-enable-multimodal``, text-only, no post (formhp-resident-1026).
    vision: str = VISION_TRANSIENT

    def validate(self) -> None:
        for name, val, allowed in (("--formhp-drafter", self.drafter, DRAFTERS),
                                   ("--formhp-dense-quant", self.dense_quant, DENSE_QUANTS),
                                   ("--formhp-head-quant", self.head_quant, HEAD_QUANTS),
                                   ("--formhp-shared-hc-quant", self.shared_hc_quant, SHARED_HC_QUANTS),
                                   ("--formhp-dense-prefill-act", self.dense_prefill_act, DENSE_PREFILL_ACTS)):
            if val not in allowed:
                raise FormHpRefused(f"{name} {val!r} is not one of {list(allowed)}")
        # formhp-int8g32-1030: head and dense are DECOUPLED (any pair; the head is measured apart from the dense set). An
        # unnamed head still follows the dense value (options_from_namespace), so the default pair is bf16 / bf16
        # (formhp-densebf16-1030).


def options_from_namespace(ns) -> FormHpOptions:
    dense = str(getattr(ns, "formhp_dense_quant", None) or "bf16")
    head = getattr(ns, "formhp_head_quant", None)
    return FormHpOptions(
        drafter=str(getattr(ns, "formhp_drafter", None) or "dflash2"),
        dense_quant=dense,
        head_quant=str(head) if head else dense,
        shared_hc_quant=str(getattr(ns, "formhp_shared_hc_quant", None) or "bf16"),
        dense_prefill_act=str(getattr(ns, "formhp_dense_prefill_act", None) or "a16"),
        kld_report=str(getattr(ns, "formhp_kld_report", None) or "on") == "on",
        draft_path=str(getattr(ns, "formhp_draft_path", "") or ""),
        model_path=str(getattr(ns, "model", "") or ""),
        heat_prior=str(getattr(ns, "formhp_heat_prior", "") or ""),
        vision=str(getattr(ns, "pdflip_vision", None) or VISION_TRANSIENT),
    )


# ------------------------------------------------------------------ argv words and env
def drafter_words(opts: FormHpOptions) -> List[str]:
    """The group-D server words of the chosen drafter (what the profile's --extra-d must carry).

    dflash2: DFlash2 drafter from its own directory, unquantised (BF16), block 8 = the trained block_size of its config
    (qsa8: the QSA pending ring sizes itself from the window; block 4 ran the drafter off its block and capped a window at
    5 accepted tokens), GDN decode on triton (fLLiper has no --linear-attn-verify-backend; the decode backend serves verify).
    mtp: NEXTN with the MTP inside the checkpoint (3 steps, top-1, 4 draft tokens like the NF line)."""
    if opts.drafter == "dflash2":
        return ["--speculative-algorithm", "DFLASH",
                "--speculative-draft-model-path", opts.draft_path or DFLASH2_DRAFT_DIR,
                "--speculative-draft-model-quantization", "unquant",
                "--speculative-num-draft-tokens", "8",
                "--mamba-ssm-dtype", "float32",
                "--linear-attn-decode-backend", "triton"]
    return ["--speculative-algorithm", "NEXTN", "--speculative-num-steps", "3", "--speculative-eagle-topk", "1",
            "--speculative-num-draft-tokens", "4",
            "--speculative-draft-model-path", opts.draft_path or opts.model_path,
            "--mamba-ssm-dtype", "float32"]


def formhp_env(opts: FormHpOptions) -> Dict[str, str]:
    """Group-D env of the layout. Registered in environ.py (FLLIPER_FORMHP*)."""
    env = {
        "FLLIPER_FORMHP": "1",
        "FLLIPER_FORMHP_DRAFTER": opts.drafter,
        "FLLIPER_FORMHP_DENSE_QUANT": opts.dense_quant,
        "FLLIPER_FORMHP_HEAD_QUANT": opts.head_quant,
        "FLLIPER_FORMHP_SHARED_HC_QUANT": opts.shared_hc_quant,
        "FLLIPER_FORMHP_DENSE_PREFILL_ACT": opts.dense_prefill_act,
        "FLLIPER_FORMHP_KLD_REPORT": "1" if opts.kld_report else "0",
    }
    if opts.heat_prior:
        env["FLLIPER_FORMHP_HEAT_PRIOR"] = opts.heat_prior
    # formhp-vision-lease-1026: always stated (an operator shell's value can never arm a lease the argv does not say):
    # "lease" = the host leases the tower per image request; "resident" / "off" = no lease
    env[VISION_LEASE_ENV] = VISION_LEASE if opts.vision == VISION_TRANSIENT else str(opts.vision)
    return env


#: formhp-q host-path cuts: group-D env DEFAULTS of the layout (an explicit --env-d value wins, unlike the
#: switches of ``formhp_env`` which may not be contradicted). Every entry is rank-uniform by construction (group D's
#: env reaches all three ranks).
#:   FLLIPER_HICACHE_DRAIN_AGREE_EVERY=8 -- the storage-queue agreement (one gloo MIN all_reduce over the TP group
#:     per scheduler round, which also lock-steps the three schedulers) runs every 8th round while it finds all
#:     queues empty, every round while it drains (unified_radix_cache._gated_drain_storage_control_queues, LS12,
#:     the 27B D line's registry value 8). NF kept 1 for its flip x HiCache D group; Form B has no flip, no P
#:     group and no KV on the peers.
#:   FLLIPER_FORMHP_HOST_ONLY_HEADS=1 -- formhp-u-1025: embed_tokens / lm_head are built FULL-VOCAB on the host and on no peer
#:     (formhp_heads.vocab_is_unsharded; the DFlash2 solo draft samples against that local head with no vocab collective).
#:     The environ default is already ON; stated here so the group-D env carries the seam the peer-detach path reads, and
#:     the planner's FORMHP-PLAN heads line and the model build read the same value.
FORMHP_ENV_DEFAULTS: Dict[str, str] = {
    "FLLIPER_HICACHE_DRAIN_AGREE_EVERY": "8",
    "FLLIPER_FORMHP_HOST_ONLY_HEADS": "1",
    # formhp-t: peer detach ON (new features on). Needs host-only heads (formhp-u,
    # FLLIPER_FORMHP_HOST_ONLY_HEADS / formhp_heads.vocab_is_unsharded), else every rank refuses by name at the
    # detach agreement.
    "FLLIPER_FORMHP_PEER_DETACH": "1",
    # formhp-v-1025 / v2-1026: the host's decode/verify windows are CAPTURED (CUDA graph, device-only window program). The environ
    # default is already ON; stated here so group D's env carries it visibly (``FORMHP-LAUNCH ... host_graph=on``). A failing
    # capture / construction falls back to the eager window BY NAME (``FORMHP-GRAPH FALLBACK eager``), never a dead boot.
    "FLLIPER_FORMHP_GRAPH": "1",
}


#: group-D env defaults that depend on the drafter. dflash2: the draft runs SOLO on the host (formhp-u host-only heads; the
#: profile's --extra-d carries ``--speculative-draft-placement solo``) AND with the compact draft cache window (DFlash2's
#: 2048-token sliding window); dflash_worker_v2 refuses that pair unless FLLIPER_DFLASH_SOLO_COMPACT=1. The night boots of
#: 26.10. injected it through a profile hook; the launcher states it itself now (an explicit --env-d value wins, the worker
#: also defaults it ON under FLLIPER_FORMHP).
DFLASH2_ENV_DEFAULTS: Dict[str, str] = {"FLLIPER_DFLASH_SOLO_COMPACT": "1"}


def drafter_env_defaults(opts: FormHpOptions) -> Dict[str, str]:
    return dict(DFLASH2_ENV_DEFAULTS) if opts.drafter == "dflash2" else {}


def parse_env_spec(spec: object) -> Dict[str, str]:
    """The launcher's 'KEY=VAL;KEY=VAL' --env-p/--env-d form -> dict (malformed entries are refused by name)."""
    out: Dict[str, str] = {}
    for item in [x for x in str(spec or "").split(";") if x.strip()]:
        if "=" not in item:
            raise FormHpRefused(f"--env-p/--env-d entry {item!r} is not KEY=VAL")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def env_spec(env: Mapping[str, str]) -> str:
    """dict -> the launcher's 'KEY=VAL;KEY=VAL' --env-d form."""
    return ";".join(f"{k}={v}" for k, v in env.items())


# ------------------------------------------------------------------ gates
def _flag_value(words: Sequence[str], flag: str) -> Optional[str]:
    val = None
    for i, w in enumerate(words):
        if w == flag and i + 1 < len(words):
            val = words[i + 1]
        elif w.startswith(flag + "="):
            val = w.split("=", 1)[1]
    return val


def flip_arming_violations(argv_words: Sequence[str], env_maps: Sequence[Mapping[str, str]]) -> List[str]:
    """Everything in argv / env that would arm the flip, front or SCHEDULER_RULES side (empty = unarmed)."""
    bad: List[str] = []
    for w in argv_words:
        flag = w.split("=", 1)[0]
        if flag in FLIP_ARMING_FLAGS:
            bad.append(f"flag {flag}")
    for m in env_maps:
        for k in m:
            if k in FLIP_ARMING_ENV or k.replace("SGLANG_", "FLLIPER_", 1) in FLIP_ARMING_ENV:
                bad.append(f"env {k}")
    # a tuple of words may itself carry --env-d / --extra-d bodies
    return sorted(set(bad))


def check_options_vs_words(opts: FormHpOptions, extra_d_words: Sequence[str]) -> None:
    """The profile's --extra-d must carry exactly the drafter the switch names (no silent mixture)."""
    algo = _flag_value(extra_d_words, "--speculative-algorithm")
    want = "DFLASH" if opts.drafter == "dflash2" else "NEXTN"
    if algo is None:
        raise FormHpRefused(
            f"--formhp-drafter {opts.drafter}: --extra-d names no --speculative-algorithm (expected {want}); "
            f"the drafter words are {' '.join(drafter_words(opts))}")
    if algo.upper() != want:
        raise FormHpRefused(
            f"--formhp-drafter {opts.drafter} needs --speculative-algorithm {want} but --extra-d carries {algo}")
    if opts.drafter == "dflash2":
        if _flag_value(extra_d_words, "--speculative-draft-model-quantization") != "unquant":
            raise FormHpRefused("DFlash2 drafter without --speculative-draft-model-quantization unquant (the drafter is BF16)")
        if _flag_value(extra_d_words, "--linear-attn-decode-backend") != "triton":
            raise FormHpRefused("DFlash2 on NF needs --linear-attn-decode-backend triton (verify rides the decode backend)")


def check_inventory(cards: Sequence[object]) -> str:
    """Roles are fixed by card (design D1): rank0 = the card with the most VRAM = attention host, the others =
    expert peers. The reference inventory is one host + two peers. ``cards`` need ``.total_mib`` (launcher Card)
    and are in the launcher's order_cards order. Identity is NVML totals, never a name substring."""
    totals = [int(getattr(c, "total_mib")) for c in cards]
    if len(totals) != 3:
        raise FormHpRefused(
            f"Form B plans one attention host and two expert peers; this inventory has {len(totals)} card(s) "
            f"{totals} MiB (the solver's posts, the tier dealing and the placement table are written for 3)")
    host, peers = totals[0], totals[1:]
    if host != max(totals) or host <= max(peers):
        raise FormHpRefused(
            f"Form B needs ONE card with the most VRAM as attention host (rank0); cards {totals} MiB have "
            f"no unique largest ({host} vs {max(peers)})")
    return f"host rank0 {host} MiB, peers {peers} MiB"


def check_form(kv_axis: Optional[str], d_kv_token_cut: Optional[str]) -> None:
    """KV is entirely on the host: no DCP token cut (the 60 DCP collectives per round are what the layout removes)."""
    cut = str(d_kv_token_cut or "off")
    if cut != "off" or str(kv_axis or "") == "qsa_forma_dcp":
        raise FormHpRefused(
            f"Form B keeps the KV entirely on the host card: --d-kv-token-cut must be off (got {cut!r}"
            f"{', form kv=qsa_forma_dcp' if str(kv_axis or '') == 'qsa_forma_dcp' else ''})")


# ------------------------------------------------------------------ planner hook and runtime gaps
@dataclass(frozen=True)
class PlannerHook:
    status: str                      # "gap" | "present"
    missing: Tuple[str, ...] = ()
    note: str = ""

    def line(self) -> str:
        if self.status == "gap":
            return f"FORMHP-PLANNER-GAP: {self.note}"
        return f"FORMHP-PLANNER: {self.note}"


def _have(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def planner_hook(find_module=_have) -> PlannerHook:
    """WP1's ``flliper.srt.formhp_plan.solve_form_hp``. A stub until WP1 is merged: it names the gap."""
    if not find_module("flliper.srt.formhp_plan"):
        return PlannerHook(
            "gap", ("flliper.srt.formhp_plan.solve_form_hp",),
            "flliper.srt.formhp_plan.solve_form_hp (WP1, branch wip/formhp-a-1025) is not merged: slots per card, cold "
            "count and the host-RAM ledger are NOT computed by this launch (the carried nf-nvfp4-d residency fractions "
            "are form-A numbers, not a Form B plan)")
    return PlannerHook(
        "present", (),
        "flliper.srt.formhp_plan is importable; the launcher calls solve_form_hp through "
        "formhp_construct.solve_boot_plan when it is given the launch options (FORMHP-PLAN lines)")


def runtime_gaps(find_module=_have) -> List[str]:
    return [f"{mod} ({what})" for mod, what in RUNTIME_MODULES if not find_module(mod)]


# ------------------------------------------------------------------ launcher entry points
def apply_drafter_spec_form(ns, opts: FormHpOptions, extra_d: Sequence[str]) -> None:
    """Make the launcher's own speculative flag family follow the drafter (DFlash2 must be the EFFECTIVE drafter).

    Without this the launcher (default ``--spec-form NEXTN``) emits its constant NEXTN family
    (``--speculative-num-steps 2 --speculative-eagle-topk 1 --speculative-num-draft-tokens 3`` plus the ReplaySSM
    ring flags) BEFORE the profile's DFLASH words in group D's argv; argparse last-wins hides the algorithm but the
    EAGLE-only knobs (num-steps/topk, which stay None for DFLASH in server_args) leak through and the launcher prices
    D with the NEXTN draft cell, and the published boot form claims draft=mtp. For ``dflash2`` the launcher is switched
    to ``--form-draft dflash`` (-> ``--spec-form DFLASH``) with the draft path and block of the profile's --extra-d
    words (one source); for ``mtp`` the NEXTN family stays and a DFLASH form statement is refused."""
    stated = getattr(ns, "form_draft", None)
    explicit_form = str(getattr(ns, "spec_form", None) or "NEXTN").upper()
    if opts.drafter != "dflash2":
        if stated == "dflash" or explicit_form == "DFLASH":
            raise FormHpRefused("--formhp-drafter mtp contradicts --form-draft dflash / --spec-form DFLASH")
        return
    if stated == "mtp":
        raise FormHpRefused("--formhp-drafter dflash2 contradicts --form-draft mtp")
    # an explicit --spec-form NEXTN is refused by pdflip.form.resolve_form (W140: --form-draft dflash contradicts it)
    # The form axis states the drafter (it also drives --spec-form DFLASH in pdflip.form.resolve_form, so the boot's
    # published form says draft=dflash, not the profile's mtp expectation); the draft path / block come from --extra-d.
    ns.form_draft = "dflash"
    ns.dflash_draft_path = _flag_value(extra_d, "--speculative-draft-model-path") or opts.draft_path or DFLASH2_DRAFT_DIR
    ns.dflash_block = int(_flag_value(extra_d, "--speculative-num-draft-tokens") or 4)


WEIGHT_CHUNKS_ENV = "FLLIPER_FORMHP_WEIGHT_CHUNKS"
#: formhp-vram-1107: Form B runs no flip, so nothing ever pauses a band of the weights: ONE weights tag pool (+ the base tag) is enough
FORMB_WEIGHT_CHUNKS = 1
WEIGHT_CHUNKS_MARKER = "FORMHP-WEIGHT-CHUNKS"


def apply_formhp_weight_chunks(ns, process_env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """formhp-vram-1107: a Form B boot carries the flip
    profiles' ``--weight-chunks 16`` -- sixteen torch_memory_saver tag pools (``weights_0 .. weights_15``) that exist so a FLIP can pause the weights band
    by band. Form B has no flip and no pause of the weights, and every private pool keeps the free bytes of its last segments out of ``empty_cache``'s reach
    (boot 230v5r PDFLIP-TAG-POOL occupancy after load: ``inactive_gib`` 0.02-0.04 per band, 0.37 GiB over the 16 bands on the 5090, the same shape on every
    3080/V100 card; FORMHP-POOLS ``graph/tag pools 777 .. 1008 MiB`` free, nobody can use them, no post books them). One band = one such tail instead of sixteen.
    ``FLLIPER_FORMHP_WEIGHT_CHUNKS=<n>`` states another count (16 = the old shape); an unstated env takes ``FORMB_WEIGHT_CHUNKS``. Returns the named line, or
    None when ``--formhp`` is off."""
    if not getattr(ns, "formhp", False):
        return None
    env = os.environ if process_env is None else process_env
    raw = str(env.get(WEIGHT_CHUNKS_ENV, "") or "").strip()
    old = int(getattr(ns, "weight_chunks", 0) or 0)
    if raw:
        try:
            want = max(0, int(raw))
        except ValueError as exc:
            raise FormHpRefused(f"{WEIGHT_CHUNKS_ENV}={raw!r} is not an integer") from exc
        why = f"stated by {WEIGHT_CHUNKS_ENV}"
    else:
        want = FORMB_WEIGHT_CHUNKS
        why = "Form B default (no flip, no pause of the weights: one tag pool instead of one per band)"
    ns.weight_chunks = want
    return (f"{WEIGHT_CHUNKS_MARKER}: --weight-chunks {old} -> {want} ({why}); every private tag pool keeps the free bytes of its last segments "
            "out of empty_cache's reach (0.37 GiB over 16 bands on the host card, boot 230v5r)")


def apply_formhp_vision_default(ns, argv_words: Sequence[str]) -> Optional[str]:
    """formhp-vision-lease-1026 (vision only LOADED when an image request comes; rule 14.10.):
    an UNSET ``--pdflip-vision`` under ``--formhp`` becomes ``transient`` -- under Form B that is the
    LEASED tower on the host (no resident tower, no plan post; per image the host borrows its own expert rows). A stated
    value wins (``resident`` = the tower kept on the host, formhp-vision-1026; ``off`` = text-only). Runs before the
    nextflash registry default (``launcher.apply_profile_vision_default``). Returns the line naming the default, or None."""
    from flliper.srt.compat_shims import FLAG_TOKENS
    from flliper.srt.pdflip import form as pdflip_form

    # either spelling of the flag family (compat_shims FLAG_TOKENS: a profile's old-token --*-vision counts as given)
    if any(pdflip_form.flag_given(list(argv_words), f"--{tok}-vision") for tok in FLAG_TOKENS):
        return None
    ns.pdflip_vision = VISION_TRANSIENT
    return (f"{VISION_DEFAULT_MARKER}: --pdflip-vision {VISION_TRANSIENT} (Form B default: the vision tower is LEASED on the "
            "HOST per image request -- nothing resident, no plan post; the host borrows rows of its own expert arena for the "
            "tower weights, encodes unsharded TP=1, restores and checksums the rows. --pdflip-vision resident = the tower "
            "kept on the host; off = text-only, images refused with HTTP 400)")


def check_vision(opts: FormHpOptions, extra_d_words: Sequence[str]) -> None:
    """The vision form must be one Form B can serve, and the profile's --extra-d must not contradict it.

    ``transient`` (formhp-vision-lease-1026) is the leased tower: group D carries ``language_model_only`` (the launcher's
    argv_d refuses an EXTRA override that drops it -- ``_refuse_if_extra_drops_transient_lmo``), the host's stage encodes."""
    if opts.vision not in (VISION_OFF, VISION_RESIDENT, VISION_TRANSIENT):
        raise FormHpRefused(f"--pdflip-vision {opts.vision!r} is not one of off / resident / transient under --formhp")
    if opts.vision != VISION_RESIDENT:
        return
    raw = _flag_value(extra_d_words, "--json-model-override-args")
    if raw is None:
        return
    import json

    try:
        over = json.loads(raw)
    except ValueError:
        over = None
    if isinstance(over, dict) and bool(over.get("language_model_only", False)):
        raise FormHpRefused(
            "--pdflip-vision resident, but --extra-d carries --json-model-override-args with language_model_only=true: "
            "argparse keeps the EXTRA override, so the host would build no tower and every image request would be "
            "refused. Drop language_model_only from --extra-d (nf-nvfp4-b.env does so for NF_FORMB_VISION=resident) "
            "or pass --pdflip-vision off")


def apply_formhp(ns, argv_words: Sequence[str], process_env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """Called once, right after argument parsing. No-op (None) unless ``--formhp``. Otherwise: validates, turns the
    single-group machinery on (``ns.d_only``), appends the Form B switches to ``ns.env_d`` and returns the line."""
    if not getattr(ns, "formhp", False):
        return None
    if getattr(ns, "teardown", False):
        return None
    vision_line = apply_formhp_vision_default(ns, argv_words)
    chunks_line = apply_formhp_weight_chunks(ns, process_env)
    if chunks_line:
        vision_line = (vision_line + "\n" if vision_line else "") + chunks_line
    opts = options_from_namespace(ns)
    opts.validate()
    extra_d = shlex.split(str(getattr(ns, "extra_d", "") or ""))
    check_options_vs_words(opts, extra_d)
    check_vision(opts, extra_d)
    env_d_map = parse_env_spec(getattr(ns, "env_d", ""))
    # --env-p is not looked at: group P never starts, its env is the carried (inert) P-cut input
    bad = flip_arming_violations(list(argv_words), [env_d_map, dict(os.environ if process_env is None else process_env)])
    if bad:
        raise FormHpRefused(
            "Form B runs without P group, front and flip (the decision E1: SCHEDULER_RULES does not apply to NF); "
            "these would arm that side: " + ", ".join(bad))
    if getattr(ns, "dual_layout", False) or getattr(ns, "dual_share", False):
        raise FormHpRefused("Form B is a single group on all cards; --dual-layout/--dual-share are another layout")
    want = formhp_env(opts)
    for k, v in want.items():
        if k in env_d_map and env_d_map[k] != v:
            raise FormHpRefused(f"--env-d {k}={env_d_map[k]} contradicts the --formhp switches ({k}={v})")
    ns.d_only = True
    serves_images = opts.vision in (VISION_RESIDENT, VISION_TRANSIENT)
    vision_env = dict(VISION_ENV_DEFAULTS) if serves_images else {}
    proc_env = dict(os.environ if process_env is None else process_env)
    if serves_images and IMAGE_MAX_PIXELS_ENV not in env_d_map and IMAGE_MAX_PIXELS_ENV not in proc_env:
        vision_env[IMAGE_MAX_PIXELS_ENV] = str(IMAGE_MAX_PIXELS_DEFAULT)
    final_env = {**FORMHP_ENV_DEFAULTS, **drafter_env_defaults(opts), **vision_env, **env_d_map, **want}
    pixel_cap = final_env.get(IMAGE_MAX_PIXELS_ENV) or proc_env.get(IMAGE_MAX_PIXELS_ENV) or "processor default"
    ns.env_d = env_spec(final_env)
    apply_drafter_spec_form(ns, opts, extra_d)
    detach = str(final_env.get("FLLIPER_FORMHP_PEER_DETACH", "1")).strip().lower() not in ("0", "false", "no", "off")
    graph = str(final_env.get("FLLIPER_FORMHP_GRAPH", "1")).strip().lower() not in ("0", "false", "no", "off")
    mrope = str(final_env.get("FLLIPER_PDFLIP_ENABLE_MROPE_IMAGE_EXTENT_ONLY", "0"))
    if opts.vision == VISION_TRANSIENT:
        vdesc = ("tower LEASED on the host per image request: borrows host expert rows, host-RAM image, restore + checksum; "
                 f"no resident post; image_max_pixels={pixel_cap}; mrope_image_extent_only={mrope}")
    elif opts.vision == VISION_RESIDENT:
        vdesc = (f"tower on the host, unsharded TP=1, rank-local; image_max_pixels={pixel_cap}; "
                 f"mrope_image_extent_only={mrope}")
    else:
        vdesc = "text-only, images refused with HTTP 400"
    vision_desc = f"vision={opts.vision} ({vdesc})"
    return ((vision_line + "\n" if vision_line else "")
            + f"FORMHP-LAUNCH: single group (d-only machinery), no P, no front, no flip, KV on the host; {vision_desc}; drafter={opts.drafter} "
            f"dense_quant={opts.dense_quant} head_quant={opts.head_quant} shared_hc_quant={opts.shared_hc_quant} dense_prefill_act={opts.dense_prefill_act} kld_report={'on' if opts.kld_report else 'off'} "
            f"(report only, tool {KLD_TOOL}; never a refusal); peer_detach={'on' if detach else 'off'} "
            f"(formhp-t: peers serve the exchange outside the scheduler, host scheduler a world of one"
            f"{'' if detach else '; OFF: peers stay TP scheduler ranks'}); host_graph={'on' if graph else 'off'} "
            f"(formhp-v: the host's decode/verify windows are CUDA-graph captured; a failing capture falls back to eager by name)")


def boot_plan_lines(cards: Sequence[object], opts: "FormHpOptions", model_dir_has_index=None) -> List[str]:
    """WP11b: the launcher CALLS the planner. WP1 solve (the launch options: drafter + dense/head precision, MTP post
    measured from the checkpoint headers) -> WP2 per-layer placement from the heat prior -> WP7 loader plan, on the card
    totals the inventory check just validated. Returns the ``FORMHP-PLAN`` lines; a planner/placement refusal is a launch refusal."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_model_switches

    from flliper.srt.expfmt.loaders.gguf import checkpoint_dir as _ckpt_dir

    _md = _ckpt_dir(opts.model_path)  # formhp-expfmt-gguf-1030: a GGUF boot names the metadata .gguf file
    # nemochonk-1219 (k1): a Mistral-format checkpoint's index is consolidated.safetensors.index.json (the plan reads its posts
    # from it: formhp_construct._measure_posts_ml5)
    model_dir = _md if (_md and any(os.path.exists(os.path.join(_md, n)) for n in
                                    ("model.safetensors.index.json", "consolidated.safetensors.index.json"))) else ""
    if opts.heat_prior and not os.path.isfile(opts.heat_prior):      # (somebody has named it: not the server's own list, which it can do without)
        raise FormHpRefused(f"--formhp-heat-prior {opts.heat_prior}: there is no such file")
    heat = opts.heat_prior or os.environ.get("FLLIPER_FORMHP_HEAT_PRIOR", "")
    totals = tuple(int(getattr(c, "total_mib")) for c in cards)
    # formhp-v100-1106 (5-card boot 230v5 refused "4 entries for 2 partner seats"): the launcher plans the SAME cards as the
    # ranks (formhp_construct S5c) -- the TP cards' NVML totals, then the external partners' budgets (PeerCard.vram_mib)
    from flliper.srt import formhp_topology as _topo_x

    # formhp-einecode 13.11.: V100 ranks that are rank-WORLD members (FLLIPER_FOREIGN_RANKS mode scheduler) are TP-world cards the host's NVML inventory lacks: the launcher plans over the
    # host cards plus their budgets (PeerCard.vram_mib), exactly as the ranks do (their gathered budgets). The planner keeps treating them as the EXTERNAL KIND of card (the V100 cap per layer,
    # fill_external's class balance, the prefill mirror): as plain TP cards the solver gave every card its floor and the slots overran the model (562 > 512 per layer, dry run 13.11.).
    # No member = the world as before.
    try:
        _members = _topo_x.world_member_cards(len(totals))
        _ext = tuple(_members) + tuple(_topo_x.external_cards(len(totals) + len(_members) - 1))
    except ValueError as exc:
        raise FormHpRefused(f"FORMHP-PEER-CARDS: {exc}") from exc
    n_tp = len(totals)
    totals = totals + tuple(int(c.vram_mib) for c in _ext)
    names = tuple(f"rank{i}" for i in range(n_tp)) + tuple(c.name or f"ext{i}" for i, c in enumerate(_ext))
    try:
        # the switches this model starts with where that is not the code's default: the server sets them for its ranks, this process plans in front of it (main-1224: 16 MiB more on the host card without)
        with formhp_model_switches.published(_md or opts.model_path):
            boot = fc.solve_boot_plan(fc.BootInputs(
                budgets_mib=totals, card_names=names, external_cards=len(_ext),
                prefill_mirror=fc._mirror_cards(n_tp, _ext), drafter=opts.drafter,
                dense_precision=opts.dense_quant, head_precision=opts.head_quant, heat_prior=heat,
                shared_hc_precision=opts.shared_hc_quant,
                model_dir=model_dir, with_loader_plan=bool(model_dir), vision_built=opts.vision == VISION_RESIDENT,
                vision_lease=opts.vision == VISION_TRANSIENT))
    except Exception as exc:  # FormHPInfeasible / PlacementError / ExpertStatsHeatError / OSError: named by class
        raise FormHpRefused(f"the Form B plan cannot be solved on cards {list(totals)} MiB: {type(exc).__name__}: {exc}") from exc
    return fc.plan_lines(boot)


def preflight(cards: Sequence[object], dry_run: bool, log, find_module=_have, opts: Optional["FormHpOptions"] = None) -> None:
    """After the card inventory is known: inventory refusal, planner-hook line, the plan itself (given the launch
    options), runtime gaps (refuse a real boot)."""
    log(f"FORMHP-INVENTORY: {check_inventory(cards)}")
    hook = planner_hook(find_module)
    log(hook.line())
    if opts is not None and hook.status == "present":
        for line in boot_plan_lines(cards, opts):
            log(line)
    gaps = runtime_gaps(find_module)
    if gaps:
        msg = "Form B runtime modules missing: " + "; ".join(gaps)
        if dry_run:
            log(f"FORMHP-RUNTIME-GAP (dry run: a real boot would refuse): {msg}")
            return
        raise FormHpRefused(msg + " -- nothing could serve the layout; merge those work packages first")


def prefill_chunk_tokens(env_value: Optional[int] = None, max_prefill_tokens: Optional[int] = None,
                         sub_chunk_rows: int = 2048) -> int:
    """Form B's --chunked-prefill-size (formhp-prefill2-1026). ``FLLIPER_FORMHP_PREFILL_CHUNK_TOKENS`` when set (> 0), else the
    server's own prefill ceiling ``--max-prefill-tokens`` (ServerArgs default 16384: the chunk the Flip forms prefilled
    with at > 5k tok/s); rounded DOWN to a whole number of exchange sub-chunks (the peers' window plan) and never below one.
    Its VRAM is not guessed here: the rank's plan books the chunk's prefill transient from the measured slope
    (``formhp_plan.prefill_chunk_growth_mib``) and buys the expert slots around it."""
    if env_value is None:
        from flliper.srt.environ import envs

        env_value = int(envs.FLLIPER_FORMHP_PREFILL_CHUNK_TOKENS.get() or 0)
    target = int(env_value)
    if target <= 0:
        if max_prefill_tokens is None:
            from flliper.srt.server_args import ServerArgs

            max_prefill_tokens = int(ServerArgs.__dataclass_fields__["max_prefill_tokens"].default)
        target = int(max_prefill_tokens)
    sub = max(1, int(sub_chunk_rows))
    return max(sub, target // sub * sub)

