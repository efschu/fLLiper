"""R1's own falsifier, built: no NEW private VRAM constant outside the ledger.

R1 says it in one line -- "Every VRAM decision anywhere resolves through
``mem_ledger`` terms. No component keeps a private constant, a private
fraction, or a private reserve" -- and names its own gate:

    *Falsifier:* grep gate -- a new module-level MiB constant used in memory
    arithmetic outside ``mem_ledger`` fails CI. (The three constants
    already replaced, 1280/1536/600, are the template for what must not
    recur.)

That gate did not exist. The mem_ledger suite pins terms, wiring, calibration
and reconciliation, and `test_module_state_ratchet.py` guards module-level
MUTABLE state -- a different concern. Nothing refused a new constant.

WHY A RATCHET AND NOT A BAN. The tree holds 43 module-level ``*_BYTES`` /
``*_MIB`` constants outside the ledger and most are NOT R1 violations: protocol
header widths (``_HEADER_BYTES``), unit constants (``GIB_BYTES``), probe sizes.
R1 is about VRAM DEMAND arithmetic, not about every number with a byte unit. So
this pins the MiB/MB/GiB-scale population -- the demand scale -- by name, and a
NEW one fails. Shrinking the list is always allowed; growing it is the failure.

THE ONE THAT IS A REAL VIOLATION, and it is why this gate is worth having:
``distributed/utils.py::_CP_TOKEN_OVERHEAD_MIB = 1536`` is subtracted from each
rank's VRAM budget to size the uneven KV split --

    avail[r] = rank_gpu_memory_mib[r] - checkpoint_share - _CP_TOKEN_OVERHEAD_MIB

-- which is a private VRAM reserve deciding a per-rank budget outside the
ledger, and its value is literally 1536, one of the three constants R1 names as
the template for what must not recur. The ledger has a measured term for
exactly this (``TERM_HARDWARE_RESIDUAL``) and REFUSES to default it: "This term
is NOT defaulted to a constant -- a constant here is the _PREDICT_OVERHEAD_MIB
guess this ledger replaces" (``mem_ledger/engine.py:1525-1533``).

It is pinned as a KNOWN VIOLATION rather than quietly accepted, so the list
carries the verdict and not just the count.
"""

import ast
import pathlib
import re
import unittest

SRT = pathlib.Path(__file__).resolve().parents[4] / "python" / "flliper" / "srt"

#: MiB/MB/GiB/GB scale only -- the VRAM DEMAND scale. Byte-scale constants
#: (header widths, probe sizes) are not what R1 is about.
DEMAND_SCALE = re.compile(r"(_MIB|_MB|_GIB|_GB)$")

#: Survivors, by "module::NAME". Each is either a legitimate non-demand use or
#: a recorded violation; the verdict lives beside the name so the list cannot
#: decay into a count.
KNOWN = {
    # ======================================================================
    # VERIFIED R1 VIOLATIONS -- private VRAM arithmetic outside the ledger
    # ======================================================================
    "distributed/utils.py::_CP_TOKEN_OVERHEAD_MIB": (
        "VIOLATION: a private VRAM reserve (1536 MiB) subtracted from each "
        "rank's budget to size the uneven KV split (utils.py:596). The ledger "
        "owns this as TERM_HARDWARE_RESIDUAL and REFUSES to default it. 1536 "
        "is one of the three values R1 names as what must not recur."
    ),
    "uneven_perf.py::_PREDICT_OVERHEAD_MIB": (
        "VIOLATION, and the sharpest one: this is the constant the ledger's "
        "own refusal message names -- 'a constant here is the "
        "_PREDICT_OVERHEAD_MIB guess this ledger replaces' "
        "(mem_ledger/engine.py:1533). The ledger replaced it; the constant "
        "did not leave."
    ),
    "uneven_perf.py::_PREDICT_MAMBA_ACT_RESERVE_MIB": (
        "VIOLATION (same family): a predicted activation reserve in MiB, "
        "outside the ledger that owns activation terms (#595)."
    ),
    "uneven_perf.py::_SOLO_HOST_WORKSPACE_MIB": (
        "VIOLATION (same family): a workspace footprint constant outside the "
        "ledger."
    ),
    # ======================================================================
    # NEEDS AUDIT -- demand-shaped, but I have not read the call site, so the
    # verdict is withheld rather than guessed. Listed so they are visible.
    # ======================================================================
    "model_executor/model_runner_kv_cache_mixin.py::MAMBA_AUTO_ACTIVATION_RESERVE_MIB": (
        "NEEDS AUDIT: an activation reserve in MiB on the sizing path. Likely "
        "a ledger term (#595 activation coverage); not read here."
    ),
    "model_executor/model_runner_kv_cache_mixin.py::MAMBA_CEILING_FIT_MIN_KV_MIB": (
        "NEEDS AUDIT: a minimum-KV floor used in ceiling fitting; may be a "
        "policy floor rather than a demand estimate."
    ),
    "models/deepseek_common/attention_forward_methods/forward_mha.py::DEFAULT_ATTN_SCRATCH_BUDGET_MIB": (
        "NEEDS AUDIT: an attention scratch BUDGET, which is demand-shaped; "
        "#595 carries attention-workspace terms."
    ),
    "planner/key_solver.py::FIXED_PROCESS_POST_MIB": (
        "NEEDS AUDIT: a fixed process post inside the PLANNER. The planner is "
        "an authority, so this may be legitimate -- but a fixed post is "
        "exactly the shape #605's measured posts replace."
    ),
    "planner/graphmem.py::BASE_MIB": (
        "NEEDS AUDIT: graph-memory base estimate inside the planner; #586 "
        "recalibrated the graph-capture term and #707 prices it per rung."
    ),
    "planner/graphmem.py::DRAFT_DECODE_MIB": (
        "NEEDS AUDIT, as BASE_MIB: a draft-decode graph footprint estimate "
        "inside the planner, of the kind #586/#707 measure per rung."
    ),
    "planner/graphmem.py::DRAFT_EXTEND_MIB": (
        "NEEDS AUDIT, as BASE_MIB: a draft-extend graph footprint estimate "
        "inside the planner, of the kind #586/#707 measure per rung."
    ),
    # ======================================================================
    # LEGITIMATE -- stated policy, unit conversion, or an allocation the
    # ledger PRICES rather than a second decision about size
    # ======================================================================
    "managers/corridor_guard.py::CORRIDOR_LAW_MIB": (
        "POLICY, not demand: the corridor law is the operator's stated free-"
        "VRAM floor (1024 MiB). The ledger prices demand; this is headroom, "
        "which R2 says is the user's."
    ),
    "managers/corridor_guard.py::DEFAULT_SEAM_ENTRY_RESERVE_MIB": (
        "POLICY default for the seam draw allowance; derived into the arming "
        "floor with the law (corridor_guard.arming_floor_mib)."
    ),
    "managers/corridor_guard.py::DEFAULT_DELTA_MIB": (
        "POLICY: how far above the floor a reclaim frees, to avoid paying a "
        "spill per allocation. Hysteresis, not demand."
    ),
    "managers/corridor_admission.py::WANT_CAP_MIB": (
        "POLICY cap on a single admission ask; bounds a request, does not "
        "size a pool."
    ),
    "managers/corridor_rebalance.py::DEFAULT_MIN_SHED_MIB": (
        "POLICY hysteresis: the smallest shed worth doing, to avoid churn."
    ),
    "managers/corridor_rebalance.py::DEFAULT_MIN_YIELD_MIB": (
        "POLICY hysteresis: the smallest yield worth acting on."
    ),
    "managers/corridor_steering.py::DEFAULT_MIN_SPREAD_MIB": (
        "POLICY hysteresis: the spread below which steering does nothing."
    ),
    "managers/kv_reshard.py::CORRIDOR_FLOOR_MIB": (
        "POLICY mirror of the corridor law for the reshard path."
    ),
    "managers/phase_flip_runtime.py::DEFAULT_SEAM_ENTRY_MARGIN_MIB": (
        "POLICY margin for seam entry; a decision threshold, not a demand "
        "estimate."
    ),
    "managers/phase_flip_runtime.py::DEFAULT_SEAM_CAP_RETIRE_HYSTERESIS_MIB": (
        "POLICY hysteresis so the seam cap's install/retire pair cannot flap."
    ),
    "managers/phase_flip_seam_reserve.py::DEFAULT_MARGIN_MIB": (
        "POLICY margin on the seam reserve: headroom above the measured draw, "
        "which R2 assigns to the user rather than to the demand model."
    ),
    "managers/phase_flip_spill.py::_MIB": (
        "UNIT CONVERSION (1024*1024), not a demand quantity."
    ),
    "planner/graphmem.py::_GIB_TO_MIB": (
        "UNIT CONVERSION (1024), not a demand quantity: it changes the units "
        "of a number, it does not decide how much VRAM anything gets."
    ),
    "layers/attention/flashinfer_workspace.py::WORKSPACE_ARCH_MIB": (
        "ALLOCATION the ledger prices: the backend's workspace width. #595 "
        "carries the ledger term for it; this is the size that term prices, "
        "not a second decision about how much VRAM to take."
    ),
    "layers/attention/flashinfer_workspace.py::WORKSPACE_DETERMINISTIC_MIB": (
        "ALLOCATION priced by the ledger, as WORKSPACE_ARCH_MIB "
        "(deterministic-mode variant)."
    ),
    "layers/attention/trtllm_mha_backend.py::DEFAULT_WORKSPACE_SIZE_MB": (
        "ALLOCATION priced by the ledger: an upstream backend default whose "
        "resulting allocation #595's workspace term accounts for."
    ),
    "layers/attention/trtllm_mla_backend.py::DEFAULT_WORKSPACE_SIZE_MB": (
        "ALLOCATION priced by the ledger: upstream backend default, MLA "
        "variant, accounted the same way as the MHA one."
    ),
    "boot_matrix/sweep.py::VRAM_IDLE_MIB": (
        "HARNESS threshold in the boot-matrix sweep, not a serving-path "
        "decision about how much VRAM anything gets."
    ),
    # ======================================================================
    # FILED BY MERGE TRAIN 2 (2026-08-17). Both surfaced when this gate was
    # merged alongside the branches that introduced them (#662-F4
    # and the boot-instrument chain). Filed with a verdict where the call site
    # was read and WITHHELD where it was not -- a baseline bump without a
    # reason is the thing this file exists to prevent.
    # ======================================================================
    "planner/boot_instruments.py::_CHAIN_TOLERANCE_MIB": (
        "NOT A DEMAND DECISION, call site read (boot_instruments.py:36-38, "
        "88-91): a rounding tolerance for VERIFYING the budget-chain "
        "identity, not for sizing anything. The emitted posts carry three "
        "decimals of a GiB, so ~1 MiB of rounding per term is expected and "
        "3.0 is the slack the comparison allows. It reserves no VRAM and "
        "gates no allocation; moving it into the ledger would put an "
        "assertion tolerance among demand terms."
    ),
    "managers/phase_flip_seam_reserve.py::DEFAULT_ARMING_MARGIN_MIB": (
        "NEEDS AUDIT: demand-shaped and knowingly so -- it is how much free "
        "VRAM the #662-F4 arming floor requires ON TOP of the corridor law "
        "(phase_flip_seam_reserve.py:495-501), so it does gate a decision "
        "about VRAM. Its own comment says it carries the same shape and "
        "default as the seam measurement's error bar, which is the argument "
        "for it being an instrument tolerance rather than a demand term. "
        "That is exactly the call this gate wants made deliberately, and it "
        "belongs to the #662-F4 owner, not to a merge train. Env-overridable "
        "via FLLIPER_PHASE_FLIP_ARMING_MARGIN_MIB, so it is at least not a "
        "silent constant."
    ),
    "pdflip/launcher.py::D_AWAKE_OVERSHOOT_MIB": (
        "NOT A DEMAND DECISION, a MEASUREMENT of this form (#1257c). Group D's "
        "awake consumption that sits OUTSIDE the --rank-gpu-memory-mib "
        "fraction -- CUDA context and BAR1 windows -- measured at 404 MiB on "
        "boot weg2onebackup2 (2026-09-07), where the 5090's continuous minimum "
        "under D was 620-684 MiB against a 1024 MiB line. It was the second "
        "half of `CORRIDOR_MIB = 1024 + 404`; #1257c split the pair because "
        "the FIRST half became a derived per-card floor "
        "(managers.corridor_guard.corridor_floor_mib) and this one did not "
        "change at all. Named here so the split is visible rather than "
        "arriving as a new unpinned constant."
    ),
    "pdflip/launcher.py::P_CORRIDOR_HOLDBACK_MIB": (
        "NOT A DEMAND DECISION, a TRANSCRIPTION of one the runtime already "
        "made (#1286). It is the boot's own 'gapped corridor holdback' post, "
        "read off the success-path line model_runner_kv_cache_mixin.py:1174 "
        "and measured at 1.000 GiB on every rank of boots weg2sb5f and "
        "weg2rg6. The launcher does not decide it; it charges it, so that the "
        "cut ranking prices what the boot will then size. Overridable with "
        "--pp-cut-corridor-holdback-mib, whose DEFAULT now follows "
        "--user-reserve-mib (#1257c): that post IS the user reserve at the "
        "runtime end (_gapped_corridor_holdback), the reserve defaults to 0 "
        "since 2026-09-09, and a pinned 1024.0 against a runtime charging "
        "0.000 would over-charge group P by a gibibyte per rank. This "
        "constant is what the expression returns at reserve 1024, which is "
        "the value both reference boots measured."
    ),
    "pdflip/corridor_budget.py::BUDGET_ALIGN_MIB": (
        "NOT A DEMAND DECISION and not a VRAM SCALE at all (#1257c). It is "
        "the 8 MiB GRANULARITY that `budgets_from_dc` already floors every "
        "budget to; the corridor cut rounds UP to the same multiple so the "
        "post-cut vector keeps that invariant without a second flooring. It "
        "decides no demand -- it only names the grid an existing decision is "
        "already expressed on. Pinned here because the name ends in _MIB and "
        "the gate reads names, not roles."
    ),
    "pdflip/launcher.py::P_PREFILL_ACTIVATION_RESERVE_MIB": (
        "NOT A DEMAND DECISION, a TRANSCRIPTION of one the runtime already "
        "made (#1286). It is the boot's own 'prefill activation reserve' "
        "post, from the same emitted line, measured at 1.000 GiB on every "
        "rank of both reference boots. Leaving it unbooked is what made the "
        "pool model publish 499,967 tokens for a cut group P sized at "
        "304,655. Overridable with --pp-cut-activation-reserve-mib."
    ),
}


#: What stood in the parts with a book of their own on the day this list was brought up to date, every constant by its name. A new one is not in it, and has to say what it is.
_LINE = "a line of the free memory: the planning target of about 1 GB, or the one below which a card counts as full; it asks for nothing itself"
_ROOM = "what a decision leaves free beside itself for the next allocation of its neighbour; it is allocated by nobody and counts as free"
_PIECE = "how much is worked on at once; the buffer is given back, or booked, by the one who does the work"
_LIMIT = "a threshold or a step: from where on a reading counts, is named or is believed, or a thing is not made at all; nothing is held back"
_UNIT = "a unit, or a price in milliseconds for a decision about time"
_SIZE = "the size of something that is there, from its shape or read from a card: a layer, a slot, a card, what a run copies"
_FORM_B = "a post of Form B's book (formhp_plan.py, formhp_vram_haus.py): priced in the plan and held against the card while the server runs"
_PAIR = "a post of the plan for two groups on the same cards (pdflip/launcher.py): priced before the start and printed with it"
_HOST = "host RAM, a disk or addresses without memory behind them: nothing of it lies on a card"
for _why, _where in (
    (_LINE, {
        "entrypoints/foreign_world_boot.py": "PLANNING_CORRIDOR_MIB", "feature_effect_lines.py": "PV_HARD_MIB PV_PLAN_MIB", "formhp_card_lend.py": "PLAN_LINE_MIB",
        "formhp_chunk_fit.py": "NEAR_OOM_MIB PLAN_LINE_MIB", "formhp_image_phase.py": "HARD_LINE_MIB", "formhp_keys_rest.py": "NEAR_MIB", "formhp_kv_elastic.py": "FLOOR_NEAR_OOM_MIB",
        "formhp_lend_rows.py": "PLAN_LINE_MIB", "formhp_peer_pfgraph.py": "FREE_FLOOR_MIB", "formhp_peer_vram.py": "NEAR_OOM_MIB", "formhp_pf2b_compute_1cat.py": "NEAR_OOM_FLOOR_MIB",
        "formhp_pf2b_exec.py": "STREAM_BUILD_FLOOR_MIB CALL_GUARD_FLOOR_MIB WIDE_KEEP_MIB", "formhp_pf2b_stages.py": "PLAN_LINE_MIB", "formhp_pf2b_v100fixed.py": "FLOOR_MIB",
        "formhp_pfpool.py": "BLOCK_LOW_DEFAULT_MIB", "formhp_seat_pages.py": "NEAR_MIB", "formhp_vram_haus.py": "NEAR_OOM_MIB PLAN_FREE_MIB", "formhp_vram_ledger.py": "NEAR_OOM_MIB", "formhp_vram_rest.py": "NEAR_OOM_MIB",
        "layers/attention/qsa/prompt_rows.py": "FREE_MIB", "layers/attention/qsa/union_reader.py": "FREE_MIB", "layers/hc_read_decode.py": "FREE_MIB", "layers/hc_read_prompt.py": "FREE_MIB",
        "layers/moe/formhp_peer_cold.py": "PEER_RING_PLAN_LINE_MIB", "layers/moe/formhp_pffp4.py": "AB_NEAR_OOM_MIB", "layers/moe/formhp_swap_cascade.py": "PSS_HARD_MIB",
        "managers/corridor_guard.py": "NEAR_OOM_MIB", "mem_cache/state_finite.py": "_NEAR_OOM_MIB", "pdflip/d_seat_vram.py": "DRIVER_ROOM_MIB", "pdflip/extend_trim.py": "CHUNKING_FLOOR_MIB",
        "pdflip/launcher.py": "P_CORRIDOR_TOP_MIB ARMING_FLOOR_MIB", "pdflip/vision_rank_runner.py": "FREE_LEFT_MIB", "pdflip/weight_exchange_shadow.py": "SHADOW_FLOOR_MIB",
        "planner/p_card_chunk.py": "NEAR_OOM_MIB", "planner/profile_couplings.py": "D_CORRIDOR_STATED_LAW_MIB",
    }),
    (_ROOM, {
        "formhp_image_hands.py": "FIRST_EXTRA_MIB REST_SLACK_MIB", "formhp_kv_elastic.py": "MAPUP_PARTIAL_MARGIN_MIB", "formhp_lend_rows.py": "STAGING_MIB DECODE_SLACK_MIB",
        "formhp_pf2b_exec.py": "STREAM_BUILD_MARGIN_MIB PIN_RETRY_ROOM_MIB", "formhp_pf2b_hostroom.py": "MARGIN_MIB", "formhp_pfpool.py": "SURPLUS_SLACK_MIB",
        "formhp_vram_haus.py": "PF2B_INSIDE_ROOM_PASS_FLOOR_MIB SEAT_LACK_MARGIN_MIB", "managers/kv_backing_relief.py": "PHASE_RELEASABLE_ACTIVATION_RESERVE_MIB",
    }),
    (_PIECE, {
        "layers/hc_mix_transient.py": "DEFAULT_BLOCK_MIB", "layers/hc_read_fused.py": "SYNC_TUNE_FLUSH_MIB", "layers/moe/formhp_card_station.py": "REFORM_MIB",
        "layers/moe/formhp_cold_stream.py": "FORM_PIECE_MIB", "layers/moe/formhp_peer_cold.py": "LANE_MIB", "layers/moe/formhp_pflevel.py": "WAVE_MIB",
        "layers/moe/formhp_swap_cascade.py": "SWAP_HARD_MIB SWAP_DECODE_RESERVE_MIB", "layers/quantization/nvfp4_marlin_inplace.py": "_DEF_BAND_MIB _DEF_CHUNK_MIB",
        "mem_cache/state_finite.py": "_GROUP_MIB", "models/ml5_exl3.py": "UNPACK_MIB", "speculative/dflash_worker_v2.py": "SELACC_SWEEP_START_MIB", "speculative/formhp_df_full.py": "SNAP_CAP_MIB",
        "speculative/formhp_sampler_parity.py": "DENSE_CHUNK_DEFAULT_MIB",
    }),
    (_LIMIT, {
        "feature_effect_lines.py": "KSB_TARGET_MIB", "formhp_arena_regrow.py": "PINS_MIN_FREE_MIB", "formhp_cards.py": "SLACK_MIB", "formhp_chash.py": "SLACK_GIB",
        "formhp_chunk_fit.py": "GOOD_SLACK_MIB ROOM_MIN_STEP_MIB CEILING_PESSIMISTIC_GAP_MIB CACHE_TRIM_MIN_RETURN_MIB C1_MIN_MIB CACHE_CREDIT_MIN_BLOCK_MIB", "formhp_embed_host.py": "PIN_MIN_MIB",
        "formhp_keys_rest.py": "SAY_MIB", "formhp_owed_alloc.py": "OWED_MIN_MIB PIN_MIN_FREE_MIB", "formhp_peer_vram.py": "LEFTOVER_MIB STAGE_TOL_MIB", "formhp_pf2b_book.py": "COVER_TOL_MIB", "formhp_pf2b_exec.py": "WIDE_HOLD_MIN_MIB",
        "formhp_pf2b_gate.py": "V100_RECUT_TOL_MIB", "formhp_pf2b_hostroom.py": "PEAK_SAY_MIB", "formhp_pfgraph.py": "PROBE_UP_MIB", "formhp_pfpool.py": "OWED_WARN_MIB BLOCK_LOW_MIN_MIB SURPLUS_MIN_MIB",
        "formhp_pool_time.py": "GREW_MIB", "formhp_short_room.py": "MISFIT_MIB", "formhp_vram_arena_acct.py": "TOL_MIB",
        "formhp_vram_ledger.py": "ROUND_MIB STEP_UP_MIN_MIB STEP_UP_MAX_MIB STEP_DOWN_MIB DEVCOLLECT_SMALL_NEED_MIB CTXPOST_MIN_LEND_MIB LEARN_DOWN_MIB STEP_DOWN_MIN_MARGIN_MIB ARENA_ENDS_TOL_MIB",
        "formhp_vram_mapper.py": "TOL_MIB SAY_STEP_MIB", "formhp_vram_rest.py": "MOVED_MIB", "formhp_vram_yield.py": "BACK_SLACK_MIB MAX_MIB", "layers/moe/formhp_exchange.py": "LAND_BOOK_STEP_MIB",
        "layers/moe/formhp_placer.py": "PARTNER_ROOM_NOTE_MIB", "layers/moe/formhp_swap_cascade.py": "SWAPROOM_TRIM_BELOW_MIB", "layers/moe/formhp_v100_host.py": "VRAM_MISMATCH_TOL_MIB",
        "managers/arena_tail_probe.py": "VERDICT_BAR_MIB", "model_executor/vram_family_census.py": "PEAK_HIGHWATER_STEP_GIB", "model_executor/vram_peak_window.py": "FOREIGN_ALLOC_MIN_MIB",
        "models/mistral_large_5.py": "STATIC_STATE_MAX_MIB", "pdflip/front.py": "MANUAL_FLIP_RESIDENCY_SLACK_MIB", "pdflip/l15_pool_peak.py": "TOTAL_TOLERANCE_MIB",
        "pdflip/launcher.py": "P_DRAFT_RESIDENT_TOL_MIB P_DRAFT_BUILD_ACCOUNTING_TOL_MIB USER_RESERVE_GRAIN_MIB", "pdflip/propose_dual.py": "BUDGET_ROUND_MIB", "pdflip/tools/attnbench.py": "BUSY_MIB",
        "pdflip/vram_actual.py": "UNATTRIBUTED_NAMED_MIB INVARIANT_TOL_MIB", "planner/p_card_chunk.py": "GROWTH_SATURATION_MIB LMEM_CAP_DROP_MIB", "speculative/formhp_penalties.py": "MOST_MIB",
    }),
    (_UNIT, {
        "formhp_image_phase.py": "DENSE_MIRROR_BACK_MS_PER_GIB ROOM_BACK_MS_PER_GIB", "formhp_pfgraph.py": "MS_A_MIB", "pdflip/d_awake_rest.py": "GIB_IN_MIB",
        "planner/expert_residency.py": "GIB_IN_MIB", "planner/graph_pool_ledger.py": "GIB_IN_MIB", "planner/p_card_chunk.py": "GIB_IN_MIB",
    }),
    (_SIZE, {
        "formhp_embed_host.py": "SLOT_GIB", "formhp_layerpf.py": "DEFAULT_COLD_GIB CHILD_EST_MIB DEFAULT_LEASE_STREAM_GIB", "formhp_pf2b_bootspec.py": "DEFAULT_V100_FREE_MIB",
        "formhp_pf2b_stages.py": "GDN_W_MIB QSA_W_MIB GDN_STATE_MIB REQ_SLOT_MIB HOST_ROOM_MIB V100_SELECT_MIB", "formhp_pfpool.py": "TEXT_OUTSIDE_MIB", "formhp_slots_budget.py": "SLOT_MIB",
        "formhp_plan.py": "SPEC_SHARED_HC_FP8_SAVINGS_GIB LM_HEAD_FP8_SAVINGS_GIB MEASURED_HOST_CARD_MIB MEASURED_PEER_CARD_MIB",
    }),
    (_FORM_B, {
        "expfmt/kernel_impl/exl3_cuda.py": "PLAN_BUNDLE_MIB PLAN_PLE_DECODE_MIB PLAN_MLP_FUSED_MIB", "formhp_chunk_fit.py": "SMALL_FIXED_MIB",
        "formhp_construct.py": "ML5_HOST_RUNTIME_EXTRA_MIB ML5_MTP_GRAPH_SEED_MIB ML5_MTP_RECORDINGS_FAMILY_MIB ML5_POOL_QWEN_UNNAMED_LUMP_MIB ML5_POOL_PASS_CREEP_SURCHARGE_MIB ML5_PASS_OVER_MIB EXL3_PASS_OVER_MIB DS41_ASKED_MISFIT_MIB",
        "formhp_pdconc.py": "SIDE_EAGER_INPUT_MIB", "formhp_pf2b_compute_1cat.py": "BOOT_GRAPH_POOL_SEED_MIB", "formhp_pf2b_hostroom.py": "OUTSIDE_FLOOR_MIB EPISODE_REGION_MIB EPISODE_RESIDUAL_MIB",
        "formhp_plan.py": "PREFILL_GROWTH_MEASURED_MIB DRAFT_VERIFY_GRAPH_MIB DRAFT_VERIFY_GRAPH_PER_SEAT_ABOVE_8_MIB DRAFT_WINDOW_GRAPH_MIB ATTENTION_WORKSPACE_MEASURED_MIB CXXLOOP_RECORD_POOL_MIB "
                          "HOST_CUDA_CONTEXT_MIB HOST_PRELOAD_CONTEXT_MIB PEER_RUNTIME_GAP_1028_MIB PEER_LADDER_GRAPH_SEED_MIB PEER_GAP_LADDER_SLACK_MIB PEER_LADDER_ZC_MIB PEER_PF_PIECE_EXEC_MIB "
                          "V100_RANK_PF_PIECES_MIB V100_FIXED_LAYER_MIB V100_LAND_BLOCK_ROW_MIB FORMB16_ALLOC_CACHE_MIB PREFILL_GRAPH_FIXED_MIB DECODE_CAPTURE_POOL_MARGIN_MIB "
                          "DECODE_CAPTURE_POOL_SEED_VERIFY_MIB ML5_EXL3_GRAPH_POOL_MIB",
        "formhp_slots_budget.py": "DECODE_CACHE_BOOKED_MIB", "formhp_vram_ledger.py": "SEED_AHEAD_POOL_MIB EXL3_FEW_ROWS_WORKSPACE_MIB EXL3_WIDE_ROWS_WORKSPACE_MIB DS41_TWO_SETS_MIB", "formhp_vram_rest.py": "PASS_OVER_MIB",
        "layers/moe/formhp_arena_1cat.py": "LAND_BLOCK_ROW_MIB", "layers/moe/formhp_v100_experts.py": "LAND_BLOCK_ROW_MIB", "speculative/formhp_draft_vocab.py": "BOOK_MIB",
        "models/deepseek_v41_dspark.py": "RECORDING_MIB", "models/deepseek_v41_server.py": "OWN_BLOCKS_MIB TABLES_MIB READ_ROW_MIB PEER_ROW_MIB", "speculative/formhp_wide_round.py": "BOOK_MIB",
    }),
    (_PAIR, {
        "pdflip/attn_head_split.py": "HELPER_FLOAT_WS_MIB INT_WS_MIB", "pdflip/bar1_windows.py": "RESERVE_MIB OVERHEAD_MIB MIN_WINDOW_MIB", "pdflip/dormant_arm.py": "WORKSPACE_MIB",
        "pdflip/draft_post.py": "DRAFT_RUNNER_BUFFER_MIB P_DRAFT_PRODUCER_TRANSIENT_MIB",
        "pdflip/launcher.py": "DC_EXPECT_5090_MIB DC_EXPECT_3080_MIB DC_RESERVE_SLACK_MIB DC_RESERVE_SLACK_NCCL_MIB DC_RECORD_MARGIN_MIB", "pdflip/propose_dual.py": "D_WEIGHTS_K0_MEASURED_MIB",
        "pdflip/propose_rules.py": "HOST_OTHER_GAP_MIB", "pdflip/propose_single.py": "CONTEXT_OVERHEAD_DEFAULT_MIB", "pdflip/wake_credit_pd.py": "KV_FIRST_MARGIN_MIB KV_FIRST_LEG_RESERVE_MIB",
        "planner/profile_couplings.py": "DUAL_P_OVERHEAD_DEFAULT_MIB D_AWAKE_OVERSHOOT_MIB",
    }),
    (_HOST, {
        "flip_nextflash_plan.py": "HOST_MARK_GIB", "formhp_plan.py": "PLE_TABLE_GIB HICACHE_PINNED_GIB", "formhp_room_copy.py": "FLOOR_DEFAULT_MIB", "formhp_va_head.py": "DEFAULT_EXTRA_MIB",
        "layers/moe/expert_offload.py": "_PINNED_EXACT_MILESTONE_GIB", "mem_cache/pinned_host_budget.py": "PINNED_HOST_RESERVE_DEFAULT_GIB", "model_loader/weight_utils.py": "_STREAM_BUDGET_DEFAULT_MIB",
        "models/deepseek_v41_server.py": "PROMPT_PINNED_MIB",
        "multimodal/processors/mistral_image_memo.py": "DEFAULT_MIB",
        "pdflip/host_ledger.py": "FLOOR_GIB CLI_RESERVE_GIB HEAP_AWAKE_GIB HEAP_DORMANT_GIB DK7_DORMANT_IMAGE_P_GIB DK7_QUIET_CG_CURRENT_GIB DK7_QUIET_STORE_USED_GIB DK7_ARM_S_GB DK7_ARM_M_MIB "
                                 "FLIP_HOST_TRANSIENT_GIB LAUNCH_WORST_CASE_MARGIN_GIB QUIET_BASELINE_CG_CURRENT_GIB FOREIGN_LOAD_PROVISIONAL_THRESHOLD_GIB RATE_LATCH_CUSHION_FLOOR_GIB "
                                 "RATE_LATCH_FILL_RISING_GIB RATE_LATCH_CUSHION_RELEVANCE_GIB RATE_LATCH_FREE_POOL_GIB LOAD_TRANSIENT_GIB LOAD_TRANSIENT_PAGECACHE_GIB LOAD_TRANSIENT_ANON_GIB ANCHORS_REFERENCE_M_MIB",
        "pdflip/idle_census.py": "PDFLIP_TRIM_MIN_GROWTH_MIB", "pdflip/l3_root_cap.py": "DEFAULT_CAP_GB",
        "pdflip/launcher.py": "XCHG_REGION_SLOT_MIB XCHG_REGION_HEADER_MIB STORE_DISK_MIN_FREE_GIB ARENA_FROM_LEDGER_FLOOR_GIB COLD_TIER_REPRICE_EPS_GIB",
        "pdflip/propose_rules.py": "LAUNCHER_MAMBA_ANCHOR_MIB", "pdflip/ring_table.py": "SIGMA_H_RECURRENCE_TOLERANCE_MIB", "pdflip/vision_row_store.py": "DEFAULT_MB",
        "planner/hicache_staging.py": "MIN_STAGING_GB BYTES_PER_GB", "planner/weg1_host_sizing.py": "DEFAULT_MAMBA_MIB DEFAULT_PER_SLOT_RANK0_MIB",
        "utils/common.py": "_DEFAULT_MEDIA_URL_MAX_FILE_SIZE_MB",
    }),
):
    for _file, _names in _where.items():
        KNOWN.update({f"{_file}::{_name}": _why for _name in _names.split()})


def _module_constants():
    """(module, NAME, value) for module-level demand-scale numeric constants."""
    found = []
    for path in sorted(SRT.rglob("*.py")):
        rel = path.relative_to(SRT).as_posix()
        if rel.startswith("mem_ledger/"):
            continue  # the ledger IS the authority; constants belong there
        try:
            tree = ast.parse(path.read_text())
        except (SyntaxError, UnicodeDecodeError):  # pragma: no cover
            continue
        for node in tree.body:
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if not isinstance(target, ast.Name):
                    continue
                if not DEMAND_SCALE.search(target.id):
                    continue
                value = node.value
                if isinstance(value, ast.Constant) and isinstance(
                    value.value, (int, float)
                ):
                    found.append((rel, target.id, value.value))
    return found


class TestNoNewPrivateVramConstant(unittest.TestCase):
    """R1's grep gate. Shrinking the list is allowed; growing it fails."""

    def test_the_srt_tree_is_scannable(self):
        """A gate that silently scanned nothing would pass forever."""
        self.assertTrue(SRT.is_dir(), f"{SRT} not found")
        self.assertGreater(len(list(SRT.rglob("*.py"))), 100)

    def test_no_unpinned_demand_scale_constant_exists(self):
        found = {f"{mod}::{name}" for mod, name, _v in _module_constants()}
        new = sorted(found - set(KNOWN))
        self.assertEqual(
            new,
            [],
            "new module-level VRAM-scale constant(s) outside mem_ledger: "
            f"{new}. R1: every VRAM decision resolves through ledger terms. "
            "If this is a ledger term, put it there; if it is not a VRAM "
            "demand decision, add it to KNOWN with the reason.",
        )

    def test_the_pin_has_not_gone_stale(self):
        """A KNOWN entry that no longer exists means the list is describing a
        tree that has moved -- shrink it, so the gate keeps meaning something."""
        found = {f"{mod}::{name}" for mod, name, _v in _module_constants()}
        stale = sorted(set(KNOWN) - found)
        self.assertEqual(stale, [], f"KNOWN lists names that no longer exist: {stale}")

    def test_every_survivor_carries_a_verdict(self):
        for key, why in KNOWN.items():
            with self.subTest(constant=key):
                self.assertGreater(
                    len(why), 40, f"{key} is listed without a real reason"
                )


class TestTheRecordedViolationStaysVisible(unittest.TestCase):
    """The point of a ratchet is that a known defect cannot quietly become
    background. This keeps the one real violation legible until it is fixed."""

    KEY = "distributed/utils.py::_CP_TOKEN_OVERHEAD_MIB"

    def test_it_is_recorded_as_a_violation_not_a_survivor(self):
        self.assertIn("VIOLATION", KNOWN[self.KEY])

    def test_its_value_is_still_one_of_the_three_r1_names(self):
        """R1 names 1280 / 1536 / 600 as the template for what must not
        recur. If this value changes, the finding needs re-reading rather
        than the number quietly drifting."""
        values = {
            v for mod, name, v in _module_constants()
            if f"{mod}::{name}" == self.KEY
        }
        self.assertEqual(values, {1536})

    def test_the_ledger_has_the_term_this_should_resolve_through(self):
        from flliper.srt.mem_ledger.engine import TERM_HARDWARE_RESIDUAL

        self.assertTrue(TERM_HARDWARE_RESIDUAL)


if __name__ == "__main__":
    unittest.main()
