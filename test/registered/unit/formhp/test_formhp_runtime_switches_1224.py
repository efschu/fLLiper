# SPDX-License-Identifier: Apache-2.0
"""Every new switch that is read while the server runs stands in formhp_pf2b_switches.NAMES from its first commit on. Two switches of the pause between two passes could not be turned in the running server, the
comparison in one boot was lost.

A line here for every newer switch that is read while the server runs; written into the switch file it reaches its reader, taken out again the boot's value is back. (A switch read once, at the
load, is named as such in its commit and is not here.)"""
from __future__ import annotations

import importlib
import json
import os
import re
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import environ  # noqa: E402
from flliper.srt import formhp_pf2b_switches as SW  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _state_only():
    from flliper.srt.managers import scheduler as S

    req = types.SimpleNamespace(_aor_flow=(90000, 60000))
    return S._formhp_state_read_open(req)


def _bell_split():
    from flliper.srt.layers.moe import formhp_ack_bell as AB

    return str(os.environ.get(AB.SPLIT_ENV, "1"))


def _outtrace():
    from flliper.srt import formhp_pfpool as pp

    pp._OT_SEEN.update(passes=pp.OUTTRACE_FIRST, asked=0)                  # behind the boot's first passes
    return pp._ot_due(False)


def _small_page():
    from flliper.srt import formhp_detach
    from flliper.srt.pdflip import turn_anchor

    was, formhp_detach.host_is_detached = formhp_detach.host_is_detached, lambda: True
    try:
        return turn_anchor.small_page_rides()
    finally:
        formhp_detach.host_is_detached = was


def _prepares_without_waiting():
    from flliper.srt.managers.pdflip_p_overlap import prepare_nosync_on

    was = os.environ.get("FLLIPER_FORMHP")
    os.environ["FLLIPER_FORMHP"] = "1"                                     # (a Form B process only)
    try:
        return prepare_nosync_on()
    finally:
        os.environ.pop("FLLIPER_FORMHP") if was is None else os.environ.__setitem__("FLLIPER_FORMHP", was)


def _late_return():
    from flliper.srt.mem_cache import kv_vmm_backing

    was = os.environ.get("FLLIPER_FORMHP")
    os.environ["FLLIPER_FORMHP"] = "1"                                     # (a Form B rank only)
    try:
        return kv_vmm_backing._late_return_on()
    finally:
        os.environ.pop("FLLIPER_FORMHP") if was is None else os.environ.__setitem__("FLLIPER_FORMHP", was)


def _rows_at_once():
    from flliper.srt.layers.moe import formhp_arena_1cat as A1

    return A1.rows_at_once_on()


def _of(module, fn, *args):
    """What ``module.fn(*args)`` says, the module loaded when it is asked."""
    return lambda: getattr(importlib.import_module(f"flliper.srt.{module}"), fn)(*args)


def _twin_rule():
    from flliper.srt.pdflip import d_twin_pass
    return d_twin_pass.enabled(dict(os.environ, FLLIPER_PDFLIP_GROUP="D"))
#: name -> (a value that is not the default, what reads it, what the reader says then)
READ_WHILE_IT_RUNS = {
    "FLLIPER_DS41_SEARCH": ("0", _of("models.deepseek_v41_index", "on"), False),
    "FLLIPER_DS41_KV_LEAVES": ("0", _of("models.deepseek_v41_keep", "leaves_on"), False),
    "FLLIPER_DS41_TOPK": ("0", _of("models.deepseek_v41_index", "topk_on"), False),
    "FLLIPER_DS41_SEARCH_FP4": ("0", _of("models.deepseek_v41_index_fp4", "on"), False),
    "FLLIPER_DS41_FAST_PRODUCTS": ("0", _of("models.deepseek_v41_server", "fast_products"), False),
    "FLLIPER_DS41_STREAMS": ("0", _of("models.deepseek_v41_streams", "on"), False),
    "FLLIPER_DS41_ENGRAM_ROWS": ("0", _of("models.deepseek_v41_engram_rows", "on"), False),
    "FLLIPER_DS41_ROWS_OVER": ("0", _of("models.deepseek_v41_over", "on"), False),
    "FLLIPER_DS41_READ_ROUNDS": ("0", _of("models.deepseek_v41_read", "on"), False),
    "FLLIPER_DS41_SHORT_PIECES": ("0", _of("models.deepseek_v41_short", "on"), False),
    "FLLIPER_FORMHP_PASS_BEHIND": ("0", _of("formhp_worker_forward", "pass_behind_on"), False),
    "FLLIPER_DS41_READ_ROWS": ("0", _of("models.deepseek_v41_read", "wide_on"), False),
    "FLLIPER_DS41_HOLD": ("0", _of("models.deepseek_v41_ahead", "hold_on"), False),
    "FLLIPER_DS41_RIDE": ("0", _of("models.deepseek_v41_ahead", "ride_on"), False),
    "FLLIPER_FORMHP_LAUNCH_FIRST": ("0", _of("models.deepseek_v41_ahead", "first_on"), False),
    "FLLIPER_DS41_ONCE_MORE": ("0", _of("models.deepseek_v41_ahead", "again_on"), False),
    "FLLIPER_DS41_WORDS_BEHIND": ("0", _of("models.deepseek_v41_words", "on"), False),
    "FLLIPER_DS41_DRAFT_METER": ("1", _of("models.deepseek_v41_meter", "on"), True),
    "FLLIPER_DS41_DRAFT_SHORT": ("1", _of("models.deepseek_v41_dspark", "short_list"), True),
    "FLLIPER_DS41_DRAW": ("0", _of("models.deepseek_v41_markov", "drawing"), False),
    "FLLIPER_DS41_TAKE": ("0", _of("models.deepseek_v41_take", "on"), False),
    "FLLIPER_DS41_DRAFT_AT_ONCE": ("0", _of("models.deepseek_v41_dspark", "at_once"), False),
    "FLLIPER_DS41_ROUND_ROWS_NOW": ("16", _of("models.deepseek_v41_server", "rows_now", 24), 16),
    "FLLIPER_DS41_PROMPT_KERNEL": ("16", _of("models.deepseek_v41_prompt_attn", "adds_up_in"), 16),
    "FLLIPER_FORMHP_GGUF_FUSED": ("0", _of("expfmt.kernel_impl.gguf_fused_sm70", "on"), False),
    "FLLIPER_FORMHP_GGUF_TILES": ("0", _of("expfmt.kernel_impl.gguf_tiles", "on"), False),
    "FLLIPER_FORMHP_GGUF_TILES_ADD": ("0", _of("expfmt.kernel_impl.gguf_tiles", "add_on"), False),
    "FLLIPER_FORMHP_V100_COLD": ("0", _of("layers.moe.formhp_v100_experts_exl3", "cold_on"), False),
    "FLLIPER_FORMHP_EDIT_READERS": ("0", _of("layers.moe.formhp_swap_cascade", "_edit_readers_on"), False),
    "FLLIPER_FORMHP_CXXRUN_BOUNDS": ("0", _of("speculative.formhp_df_run", "bounds_fresh_on"), False),
    "FLLIPER_FORMHP_GRAMMAR_OVERLAP": ("0", _of("speculative.spec_grammar_overlap", "on"), False),
    "FLLIPER_FORMHP_CXXLOOP_GRAMMAR": ("0", _of("speculative.formhp_cxx_tail", "grammar_on"), False),
    "FLLIPER_FORMHP_V100_ROWS_AT_ONCE": ("0", _rows_at_once, False),
    "FLLIPER_FORMHP_STATE_WRITE_SPREAD": ("0", _of("pdflip.arena_write", "state_write_spread"), False),
    "FLLIPER_FORMHP_FLAG_WORD": ("0", _of("layers.moe.formhp_transport", "flag_word_on"), False),
    "FLLIPER_FORMHP_PF_OVERLAP_SHORT_A": ("1", _of("formhp_pf_overlap", "a_chunks", 4, 4, 8000, 2048), 1),
    "FLLIPER_FORMHP_PF_RANGES_PROBE_EVERY": ("8", lambda: importlib.import_module("flliper.srt.formhp_pf_overlap").RangePolicy().probe_every(), 8),
    "FLLIPER_FORMHP_PASS_END": ("0", _of("layers.moe.formhp_pass_end", "on"), False),
    "FLLIPER_FORMHP_FREE_SEGMENT": ("1", _of("mem_cache.allocator.paged", "free_segment_on"), True),
    "FLLIPER_FORMHP_KV_FEW_PIECES": ("0", _of("mem_cache.allocator.paged", "few_pieces_on"), False),
    "FLLIPER_FORMHP_PROMPT_ROWS": ("24576", _of("formhp_piece", "asked"), 24576),
    "FLLIPER_FORMHP_PROMPT_ROWS_COMPANY": ("1", lambda: os.environ.get("FLLIPER_FORMHP_PROMPT_ROWS_COMPANY", "0"), "1"),
    "FLLIPER_FORMHP_NEXT_QUESTION": ("0", _of("formhp_vram_haus", "next_question_on"), False),
    "FLLIPER_FORMHP_SMALL_PASS_ROWS": ("2816", _of("formhp_chunk_fit", "small_pass_rows"), 2816),
    "FLLIPER_FORMHP_SHORT_REST": ("0", _of("formhp_scheduler_hooks", "short_rest_on"), False),
    "FLLIPER_FORMHP_PFHYB_UPLINK_GBPS": ("20", _of("layers.moe.formhp_pfhyb", "uplink_now"), 20.0),
    "FLLIPER_FORMHP_TOOK_PRICE": ("0", _of("formhp_chunk_fit", "took_price_on"), False),
    "FLLIPER_HICACHE_L3_CHECK_THREADS": ("1", _of("mem_cache.hicache_storage", "l3_check_threads"), 1),
    "FLLIPER_HICACHE_L3_READ_DIRECT": ("0", _of("mem_cache.hicache_storage", "l3_read_direct_on"), False),
    "FLLIPER_HICACHE_L3_READ_THREADS": ("8", _of("mem_cache.hicache_storage", "l3_read_threads"), 8),
    "FLLIPER_HICACHE_L3_PAGE_SUM": ("0", _of("mem_cache.storage.file.pageio", "page_sum_on"), False),
    "FLLIPER_FORMHP_L3D_PERSIST": ("0", _of("mem_cache.l3_own_requests", "mode"), 0),
    "FLLIPER_FORMHP_KV_RESERVE_RELEASE_SHARE": ("1", _of("formhp_kv_elastic", "release_share"), 1.0),
    "FLLIPER_FORMHP_PFEXPERTS_MIN_ROWS": ("256", _of("layers.moe.formhp_pfexperts", "min_rows"), 256),
    "FLLIPER_FORMHP_PEER_QUIET_S": ("5", _of("formhp_devorder", "quiet_s"), 5.0),
    "FLLIPER_FORMHP_PF_OWN": ("6", _of("layers.moe.formhp_pf_own", "setting"), 6),
    "FLLIPER_FORMHP_KVS_WIDE_WAY": ("0", _of("formhp_kvstream", "wide_way_on"), False),
    "FLLIPER_FORMHP_COPY_AGAIN": ("0", _of("mem_cache.copy_again", "most"), 0),
    "FLLIPER_FORMHP_L3_ROOM": ("0", lambda: bool(environ.envs.FLLIPER_FORMHP_L3_ROOM.get()), False),
    "FLLIPER_FORMHP_L3_PASS_FIRST": ("0", _of("mem_cache.l3_pass_first", "on"), False),
    "FLLIPER_FORMHP_L2_ROOM": ("0", _of("mem_cache.l2_room", "on"), False),
    "FLLIPER_MAMBA_SLOT_ZERO_FILL": ("0", _of("mem_cache.memory_pool", "slot_zero_fill_on"), False),
    "FLLIPER_FORMHP_L3_OWN_RIDS": ("messung-", _of("mem_cache.l3_own_requests", "own", "messung-4"), True),
    "FLLIPER_FORMHP_PIN_LOCK": ("0", _of("formhp_pin_lock", "on"), False),
    "FLLIPER_FORMHP_ROUTER_F32": ("1", _of("layers.moe.formhp_router_f32", "on"), True),
    "FLLIPER_FORMHP_PF_RELIEF_TELL": ("0", _of("layers.moe.formhp_pf_relief", "tell_on"), False),
    "FLLIPER_FORMHP_PF_RELIEF_MIN_CHUNKS": ("3", _of("layers.moe.formhp_pf_relief", "min_chunks"), 3),
    "FLLIPER_ML5_EXPERTS_PREFILL_KERNEL": ("halves", _of("layers.moe.ml5_experts_way", "word"), "halves"),
    "FLLIPER_FORMHP_PF_RELIEF_SHARE": ("72", _of("layers.moe.formhp_pf_relief", "share_now", 88), 72),
    "FLLIPER_FORMHP_PF_RELIEF_PRICE": ("0", _of("layers.moe.formhp_pf_relief", "price_on"), False),
    "FLLIPER_FORMHP_PEER_COLD_PASS": ("1", _of("layers.moe.formhp_peer_cold", "pass_way"), "1"),
    "FLLIPER_FORMHP_PF_RELIEF_ALL_ROWS": ("9000", _of("layers.moe.formhp_pf_relief", "all_rows"), 9000),
    "FLLIPER_FORMHP_PF_RELIEF_FROM_ROWS": ("3000", _of("layers.moe.formhp_pf_relief", "from_rows"), 3000),
    "FLLIPER_FORMHP_PF_RELIEF_COLD_FROM": ("0", _of("layers.moe.formhp_pf_relief", "cold_from"), 0),
    "FLLIPER_FORMHP_PF_RELIEF_AHEAD": ("0", _of("layers.moe.formhp_pf_relief", "ahead_on"), False),
    "FLLIPER_FORMHP_PF_RELIEF_BY_SHARE": ("0", _of("layers.moe.formhp_pf_relief", "by_share_on"), False),
    "FLLIPER_FORMHP_PF_RAM_ASK": ("2", lambda: os.environ.get("FLLIPER_FORMHP_PF_RAM_ASK", "1"), "2"),
    "FLLIPER_FORMHP_GDN_PROMPT_ONE_ROWS": ("256", _of("layers.gdn_prompt", "one_rows"), 256),
    "FLLIPER_FORMHP_PFGRAPH_GDN_PROMPT": ("0", _of("layers.gdn_prompt", "recorded_on"), False),
    "FLLIPER_FORMHP_PFGRAPH_REPLAY": ("0", _of("formhp_pfgraph", "replay_on"), False),
    "FLLIPER_FORMHP_SCHED_CORE_LEAVE": ("0", lambda: os.environ.get("FLLIPER_FORMHP_SCHED_CORE_LEAVE", "1"), "0"),
    "FLLIPER_FORMHP_PF_RELIEF_SIT_OUT_COLD": ("0", _of("layers.moe.formhp_pf_relief", "sit_out_cold_on"), False),
    "FLLIPER_FORMHP_V100_FRESH_ASK": ("0", _of("formhp_peer_vramask", "fresh_on"), False),
    "FLLIPER_FORMHP_ANCHOR_KNOWN": ("0", _of("mem_cache.anchor_async_read", "known_on"), False),
    "FLLIPER_FORMHP_MATCH_AGAIN": ("0", _of("formhp_scheduler_hooks", "match_again_on"), False),
    "FLLIPER_FORMHP_TWIN_ROOM": ("0", _of("formhp_scheduler_hooks", "twin_room_on"), False),
    "FLLIPER_PDFLIP_D_TWIN_RESULT_FIRST": ("0", _of("pdflip.d_twin_pass", "result_first_on"), False),
    "FLLIPER_PDFLIP_D_TWIN_PASS": ("0", _twin_rule, False),
    "FLLIPER_PDFLIP_D_TWIN_RUNNING": ("0", _of("pdflip.d_twin_pass", "running_on"), False),
    "FLLIPER_FORMB_SYSTEM_STATE": ("0", _of("pdflip.turn_anchor", "system_state_on"), False),
    "FLLIPER_FORMHP_LIVE_AUDIT_SLICE": ("0", _of("layers.moe.formhp_live_audit", "in_slices"), False),
    "FLLIPER_FORMHP_LIVE_AUDIT_SWEEP_MIN": ("60,240", _of("layers.moe.formhp_live_audit", "sweep_min", 1), 240.0),
    "FLLIPER_FORMHP_LIVE_AUDIT_S": ("10", _of("layers.moe.formhp_live_audit", "period_s"), 10.0),
    "FLLIPER_FORMHP_LIVE_AUDIT_N": ("16", _of("layers.moe.formhp_live_audit", "n_per_tier", False), 16),
    "FLLIPER_FORMHP_PLE_INTAKE": ("0", _of("models.qwen4_exp_ple_ahead", "intake_on"), False),
    "FLLIPER_FORMHP_CHUNK_SERIES_WIDTH": ("0", _of("formhp_chunk_fit", "_switch", "FLLIPER_FORMHP_CHUNK_SERIES_WIDTH"), False),
    "FLLIPER_FORMHP_PFPOOL_DRAFT_TAIL": ("0", _of("formhp_pfpool", "_env_on", "FLLIPER_FORMHP_PFPOOL_DRAFT_TAIL", True), False),
    "FLLIPER_FORMHP_SOFT_LINE_REST": ("0", _of("formhp_chunk_fit", "soft_rest_on"), False),
    "FLLIPER_FORMHP_PRICE_LEAST": ("0", _of("formhp_chunk_fit", "price_least_on"), False),
    "FLLIPER_FORMHP_STATE_ONLY_READ": ("0", _state_only, None),
    "FLLIPER_FORMHP_PF_OVERLAP_LOGPROB": ("0", _of("formhp_pf_overlap", "logprob_on"), False),
    "FLLIPER_FORMHP_NO_ANSWER_S": ("7.5", lambda: float(environ.envs.FLLIPER_FORMHP_NO_ANSWER_S.get()), 7.5),
    "FLLIPER_FORMHP_ACK_BELL_SPLIT": ("0", _bell_split, "0"),
    # main-1224: what came with the merge of the three models and with the 95B's line
    "FLLIPER_FORMHP_LAYERPF_ANY_GAIN": ("0", _of("formhp_layerpf", "_any_gain_on"), False),
    "FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS": ("512", _of("formhp_pf_overlap", "min_range_rows", 2048), 512),
    "FLLIPER_FORMHP_SEAT_NEXT_PASS": ("0", _of("formhp_seats", "next_pass_on"), False),
    "FLLIPER_FORMHP_PROBE_HEAT": ("1", _of("formhp_probes", "count_on"), True),
    "FLLIPER_FORMHP_TWINS": ("1", _of("formhp_twins", "on"), True),
    "FLLIPER_FORMHP_BRANCH_SMALL_PAGE": ("0", _small_page, False),
    "FLLIPER_FORMHP_PREPARE_NOSYNC": ("0", _prepares_without_waiting, False),
    "FLLIPER_FORMHP_LAND_BOOK_ASK": ("1", _of("layers.moe.formhp_exchange", "_env_on", "FLLIPER_FORMHP_LAND_BOOK_ASK", False), True),
    "FLLIPER_FORMHP_KV_VMM_LATE_RETURN": ("0", _late_return, False),
    "FLLIPER_FORMHP_LEND_ROWS_REST": ("0", _of("formhp_lend_rows", "rest_on"), False),
    "FLLIPER_FORMHP_LEND_PAUSE": ("0", _of("formhp_lend_rows", "pause_on"), False),
    "FLLIPER_FORMHP_COLLECT_LEAD": ("2", _of("layers.moe.formhp_collect_window", "lead_windows"), 2),
    "FLLIPER_FORMHP_COLLECT_WINDOW": ("4096", _of("layers.moe.formhp_exchange", "_env_rows", "FLLIPER_FORMHP_COLLECT_WINDOW", "0"), 4096),
    "FLLIPER_FORMHP_STAGE_WHEN_USED": ("0", _of("layers.moe.formhp_swap_cascade", "stage_when_used_on"), False),
    "FLLIPER_FORMHP_SEND_WINDOW": ("4096", _of("layers.moe.formhp_send_window", "most_rows"), 4096),
    "FLLIPER_FORMHP_PF_OVERLAP_TRACK_LISTS": ("0", lambda: bool(environ.envs.FLLIPER_FORMHP_PF_OVERLAP_TRACK_LISTS.get()), False),
    "FLLIPER_FORMHP_PFPOOL_OUTTRACE_EVERY": ("1", _outtrace, True),
    "FLLIPER_FORMHP_HEAT_ORDER": ("0", _of("layers.moe.formhp_heat_order", "on"), False),
    "FLLIPER_FORMHP_PROMPT_FIRST": ("0", _of("layers.moe.formhp_bufswap_exec", "prompt_first_on"), False),
    "FLLIPER_FORMHP_LENT_HEAT": ("0", _of("layers.moe.formhp_lent_heat", "on"), False),
    "FLLIPER_FORMHP_HEAT_DIRECT": ("0", _of("layers.moe.formhp_heat_order", "direct_on"), False),
    "FLLIPER_FORMHP_ROUNDS_AHEAD": ("0", _of("formhp_rounds_ahead", "on"), False),
    "FLLIPER_FORMHP_LATE_RECORD": ("0", _of("layers.moe.formhp_swap_cascade", "late_record_on"), False),
    "FLLIPER_DS41_ROUTER_BIAS": ("fp16", _of("models.deepseek_v41_router", "wanted"), False),
    "FLLIPER_FORMHP_ROWS_FIRST": ("0", _of("layers.moe.formhp_bufswap_exec", "rows_first_on"), False),
    "FLLIPER_FORMHP_XCHG_ROUND_END": ("0", _of("layers.moe.formhp_bufswap_exec", "round_end_on"), False),
    "FLLIPER_FORMHP_XCHG_ROUND_REST": ("0", _of("layers.moe.formhp_bufswap_exec", "round_rest_on"), False),
    "FLLIPER_FORMHP_TEXT_REPEAT": ("0", _of("speculative.formhp_text_repeat", "on"), False),
    "FLLIPER_FORMHP_TEXT_ALIKE": ("0", _of("speculative.formhp_text_repeat", "on", "FLLIPER_FORMHP_TEXT_ALIKE"), False),
    "FLLIPER_FORMHP_RECORD_FIRST": ("1", _of("layers.moe.formhp_swap_cascade", "record_first_on"), True),
    "FLLIPER_FORMHP_RAM_FAR": ("0", _of("layers.moe.formhp_ram_far", "on"), False),
    "FLLIPER_FORMHP_RAM_ONE_JOB": ("0", _of("layers.moe.formhp_ram_refill", "one_job_on"), False),
    "FLLIPER_FORMHP_XCHG_ONE_CALL": ("0", _of("layers.moe.formhp_xchg_plan", "on"), False),
    "FLLIPER_FORMHP_PEER_RAM_LANE": ("1", _of("layers.moe.formhp_peer_ram", "on"), True),
    "FLLIPER_FORMHP_V100_LANE_GIVES_WAY": ("0", _of("layers.moe.formhp_bufswap_peer", "gives_way_on"), False),
    "FLLIPER_FORMHP_RAM_SHARE_LOOK": ("0", _of("layers.moe.formhp_ram_share", "look_on"), False),
    "FLLIPER_FORMHP_CPU_BIG_PIECES": ("0", _of("layers.moe.formhp_cpu_tier", "big_pieces_on"), False),
    "FLLIPER_FORMHP_CPU_ALONG_INPUT": ("0", _of("layers.moe.formhp_cpu_tier", "along_input_on"), False),
    "FLLIPER_FORMHP_PD_HALVES": ("0", _of("models.deepseek_v41_pd", "halves_on"), False),
    "FLLIPER_FORMHP_PD_STAY": ("1", _of("formhp_pd_tools", "stays"), True),
    "FLLIPER_FORMHP_PD_GUESTS": ("0", _of("formhp_pd_room", "guests_most"), 0),
    "FLLIPER_FORMHP_PD_SHELF": ("0", _of("formhp_pd_room", "shelf_on"), False),
    "FLLIPER_FORMHP_PD_SHELF_LEAVES_GIB": ("1.5", _of("formhp_pd_room", "shelf_leaves"), 1.5),
    "FLLIPER_FORMHP_CARD_PATHS": ("0", _of("layers.moe.formhp_card_paths", "on"), False),
    "FLLIPER_FORMHP_V100_DIRECT": ("0", _of("layers.moe.formhp_card_station", "open_now"), False),
}


@pytest.fixture(autouse=True)
def _file(monkeypatch, tmp_path):
    p = tmp_path / "pf2b-switches.json"
    monkeypatch.setenv(SW.FILE_ENV, str(p))
    monkeypatch.setitem(SW._ST, "sig", None)
    for k in ("boot", "set"):
        monkeypatch.setitem(SW._ST, k, {})
    for k in READ_WHILE_IT_RUNS:
        monkeypatch.delenv(k, raising=False)
    yield p
    for k in READ_WHILE_IT_RUNS:
        os.environ.pop(k, None)


@pytest.mark.parametrize("name", sorted(READ_WHILE_IT_RUNS))
def test_the_switch_file_reaches_the_reader(name, _file, caplog):
    value, reads, says = READ_WHILE_IT_RUNS[name]
    assert name in SW.NAMES or name.startswith(SW.PREFIXES)
    before = reads()
    assert before != says, "the example value must not be the default"
    _file.write_text(json.dumps({name: value, "label": "t"}))
    with caplog.at_level("INFO", logger=SW.logger.name):
        SW.apply("poll")                              # (what it returns says who was quicker, this call or the module's own thread; what holds is the reader's answer)
        assert reads() == says
    assert re.search(rf"poll pid=\d+ label=t: {SW._short(name)}={re.escape(value)}", caplog.text)      # the line the measuring tool waits for
    _file.unlink()
    SW.apply("poll")
    assert reads() == before


def test_a_name_stands_once():
    assert len(SW.NAMES) == len(set(SW.NAMES))


#: named in the module's comments although the switch file does not turn them: read once, at the boot
ONLY_AT_THE_BOOT = {"FLLIPER_FORMHP_PEER_BOTH_ROWS", "FLLIPER_ML5_WINDOW_FORK", "FLLIPER_FORMHP_MTP_PROBE", "FLLIPER_FORMHP_MTP_RULE_NODES"}


def test_every_switch_the_module_describes_is_one_the_file_turns():
    """A name had been put into a comment beside the list instead of the list: described, asked for in a measurement's plan, and without any effect in the running server. Nothing said so."""
    with open(SW.__file__, encoding="utf-8") as f:
        described = {m for line in f if line.lstrip().startswith("#") for m in re.findall(r"FLLIPER_[A-Z0-9_]+", line)}
    dead = sorted(n for n in described - set(SW.NAMES) - ONLY_AT_THE_BOOT if not n.startswith(tuple(SW.PREFIXES)))
    assert len(described) > 60 and not dead, f"described, but no switch file reaches them: {dead}"
    assert all(n.startswith("FLLIPER_") and n == n.strip() and n.count("FLLIPER_") == 1 for n in SW.NAMES)      # (a comma that is missing between two of them makes one name of both)
