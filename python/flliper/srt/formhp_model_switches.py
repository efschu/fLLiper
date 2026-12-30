# SPDX-License-Identifier: Apache-2.0
"""FORMHP-MODEL-SWITCHES: what a model starts with where that is not the code's own default.

Form B serves three models: Qwen3.8-Flash-Next (``qwen``), Mistral Large 5 with MXFP4 experts (``ml5``, NemoChonk-Nano 95B) and with EXL3 experts (``ml5-exl3``, NemoChonk-Flash 422B). They were developed in
three lines beside each other until 24.12.2026, each measured on its own model, and nearly every new switch is on by default. Put together, what one line had built would have come on for the other two
models as well, on the day of the merge and all at once. This table keeps each model at what it ran with before: a line here says "nobody has measured this on this model yet", nothing more.

HOW A LINE GOES. Somebody turns the switch on for the model (the start's environment always wins, most of them also turn in the switch file, formhp_pf2b_switches), measures it, and takes the line out.
A switch that is new goes in here for every model it reaches and was not measured on -- for as long as that takes, no longer: a new rule is on by default. What the newest
lines wait for stands beside them ("missing: ...") and on the page, docs/flliper/model_defaults.md, "Next to be measured"; a test keeps the two in step.

WHERE IT ACTS. :func:`publish` puts the values into the environment of the process that starts the server (``ServerArgs``, before anything reads a switch), every rank and the front inherit them -- the way
``configs.mistral_large_5.publish_vision_lease_default`` publishes the vision mode. Only under Form B (``FLLIPER_FORMHP=1``) and only names the start did not set itself. One line in the log says which.

NOT IN HERE: rules without a switch that hang on the model's own data (``formhp_chunk_fit.saturating_model``, the expert format), and switches only another model's code reads."""

from __future__ import annotations

import contextlib
import json
import logging
import os
from typing import Any, Dict, Iterator, Mapping, MutableMapping, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-MODEL-SWITCHES"
QWEN, ML5, ML5_EXL3 = "qwen", "ml5", "ml5-exl3"

#: from the Qwen's line, generic code: what a prompt's pass may take, how it runs, who moves for it
_FROM_QWEN: Dict[str, str] = {
    # memory: the price of a pass, the line it keeps, the places of the experts
    "FLLIPER_FORMHP_CHUNK_NEED": "0",
    "FLLIPER_FORMHP_CHUNK_SHORT": "0",
    "FLLIPER_FORMHP_TOOK_PRICE": "0",                  # missing: follow-up questions of 100 to 4 000 new tokens: the lines FORMHP-TOOK-PRICE (they are written while it is off, too), no pass over its price
    "FLLIPER_FORMHP_SMALL_PASS_ROOM": "0",
    "FLLIPER_FORMHP_PFPOOL_BOOT_SEED": "0",
    "FLLIPER_FORMHP_SEAT_NEXT_PASS": "0",
    "FLLIPER_FORMHP_KV_RESERVE_RELEASE_SHARE": "1",    # missing: rounds beside a release (the lines RESERVE release, ms per round) and a follow-up question while the host is below its floor
    "FLLIPER_FORMHP_HOST_LAYER_FLOOR": "1",
    "FLLIPER_FORMHP_MOVE_FIRST": "0",
    "FLLIPER_FORMHP_AHEAD_COPY": "0",
    "FLLIPER_FORMHP_PROMO_EVEN": "0",
    "FLLIPER_FORMHP_EDIT_READERS": "0",                # missing: follow-up questions while experts are exchanged (the wait in front of the first plan); 422B also: its exchange writes rows in host RAM
    # a prompt's pass
    "FLLIPER_FORMHP_PF_RANGES_PROBE_EVERY": "32",      # missing: a prompt of 200 000 tokens cut in two and in three ranges, two passes of each at least: which takes less time (the 95B's rule goes to three now and then)
    "FLLIPER_FORMHP_PFSEND_ASIDE": "0",
    "FLLIPER_FORMHP_FLAG_VIEW": "0",                   # missing: a prompt of 200 000 tokens, the time of a piece; the line FORMHP-FLAG-VIEW ON of every 3080
    "FLLIPER_FORMHP_SEATPUT": "0",
    "FLLIPER_FORMHP_PFEXPERTS": "0",
    "FLLIPER_FORMHP_COLD_BESIDE": "0",
    "FLLIPER_FORMHP_KVS_ROLL": "0",
    "FLLIPER_FORMHP_KVS_ROLL_AHEAD": "0",
    "FLLIPER_FORMHP_QSA_PROMPT": "0",
    "FLLIPER_FORMHP_DENSE_H": "0",
    "FLLIPER_FORMHP_DENSE_H_BOOT": "0",
    "FLLIPER_FORMHP_PFGRAPH_MIN_GAIN": "0.1",
    "FLLIPER_FORMHP_LAYERPF_ANY_GAIN": "0",            # (a window of several ranges has never run on either model)
    "FLLIPER_FORMHP_PEER_COLD_PASS": "1",              # missing: twenty follow-up questions of 65 to 128 new tokens with it at auto, then 1, then auto: the time of a pass. It can help where no expert lies in host RAM
    "FLLIPER_FORMHP_PREPARE_NOSYNC": "0",              # missing: a prompt of 200 000 tokens, the pause between two pieces. 95B: with FORMHP-PASS-AHEAD, which builds on this and the next line
    "FLLIPER_FORMHP_LAND_BOOK_ASK": "1",               # missing: the same prompt, the time of a piece and the least free memory of each card
    # a decode round and its drafter
    "FLLIPER_FORMHP_BF16_ROWS": "0",
    "FLLIPER_FORMHP_GDN_ASIDE": "0",
    "FLLIPER_FORMHP_ROPE_ROWS": "0",
    "FLLIPER_FORMHP_ROPE_ROWS_PROMPT": "0",
    "FLLIPER_FORMHP_ROPE_HOST": "0",
    "FLLIPER_FORMHP_DRAFT_TAIL": "0",
    "FLLIPER_FORMHP_SELECTOR_ACCEPT": "0",
    # what is read once, at the start: two starts to compare it ("missing (start)")
    "FLLIPER_FORMHP_MTP_RING_CELLS": "bf16",           # missing (start): decoding with 1 session and with all of them, code and tool calls: tokens a round and tokens a second; no line FORMHP-MTP-RING FALLBACK
    "FLLIPER_ML5_LN_FUSED": "0",                       # missing (start): the same: the time of a round, right answers
    "FLLIPER_FORMHP_KVS_MANY": "0",                    # missing (start): the same; the log says MANY=1 selftest=PASSED
    "FLLIPER_FORMHP_TAIL_QUICK": "0",                  # missing: a start with it on, then off / on / off in the switch file: the time of a round; the log says FORMHP-TAIL-QUICK ON
    "FLLIPER_FORMHP_DOOR_EARLY": "0",                  # missing: a start with it on, then off / on / off in the switch file: the time of a round; the log says FORMHP-DOOR-EARLY ON. It can help only behind a layer without an expert of the CPU's
    # the pools of the recurrent states
    "FLLIPER_MAMBA_SLOT_ZERO_FILL": "0",               # missing: twenty short questions one behind the other: the time to the first token, the same answers without a temperature
    # the front, the scheduler's core and the audit of the live experts
    "FLLIPER_FORMHP_TWINS": "0",                       # missing: two prompts of some 7 000 tokens with the same beginning at once, then the second one some ms behind the first, off / on: the time to the second one's first token, right answers, no line "NOT THERE" or MISSED
    "FLLIPER_FORMHP_FRONT_QUICK": "0",                 # missing: a chat of 200 000 tokens that goes on: the time in front of its first token, the same ids
    "FLLIPER_FORMHP_SCHED_CORE_LEAVE": "0",            # missing: decoding for some minutes with 1 and 8 sessions: the line "went off its core before their first line", the rate as before
    "FLLIPER_FORMHP_LIVE_AUDIT_SLICE": "0",            # missing: follow-up questions while experts are exchanged: how long an exchange waits for the audit, no finding of it lost
    # the pools, the prefix tree and the store behind it
    "FLLIPER_FORMHP_POOL_REBUILD": "0",
    "FLLIPER_FORMHP_ROUND_END": "0",
    "FLLIPER_FORMHP_STATE_ONLY_READ": "0",
    # instruments that mark a round or a pass on the card, or time the scheduler's thread
    "FLLIPER_FORMHP_PFLINE": "0",
    "FLLIPER_FORMHP_TAILCLOCK": "0",
    "FLLIPER_FORMHP_PEER_CARDCLOCK": "0",
}

#: from the Qwen's line, for boots with V100s among the partner cards
_FROM_QWEN_V100: Dict[str, str] = {
    "FLLIPER_FORMHP_SEAT_ROWS": "off",
    "FLLIPER_FORMHP_SEAT_ROWS_FETCH": "0",
    "FLLIPER_FORMHP_TO_HOST_PUSH_MIXED": "0",
    "FLLIPER_FORMHP_V100_ONE": "0",
    "FLLIPER_FORMHP_V100_MEND": "0",
    "FLLIPER_FORMHP_V100_RUNG_MIB": "16",               # (the plan's post for one decode graph of a V100, as it was booked before)
    "FLLIPER_FORMHP_PF_RELIEF_OVERLAP": "0",
    "FLLIPER_FORMHP_PF_RELIEF_SIT_OUT": "0",
    "FLLIPER_FORMHP_PF_RELIEF_SIT_OUT_PART": "0",
    "FLLIPER_FORMHP_PF_RELIEF_SIT_OUT_COLD_N": "1",
    "FLLIPER_FORMHP_PF_RELIEF_HALVES": "0",            # missing: a start with FLLIPER_FORMHP_PF_RELIEF_PEER_SLOTS=96: the line BLOCK 192 slots in two halves on each 3080, their least free memory beside a prompt of 200 000 tokens, how often all V100s sit a pass out
    "FLLIPER_FORMHP_PF_RELIEF_TWO": "0",
    "FLLIPER_FORMHP_PF_RELIEF_TELL": "0",              # missing: with the V100s in: questions of 2 100 to 4 000 new tokens on / off / on: the time of a pass (told=nobody in FORMHP-PFOVERLAP), right answers
    "FLLIPER_FORMHP_PF_RELIEF_WANT_COLD": "0",
    "FLLIPER_QSA_TOPK_SAMPLE_FROM": "0",               # missing: a card's times for 2 048 of a row (these models' number), then a prompt of 200 000 tokens on / off / on: the time of a pass, right answers
}

#: from the 422B's line, generic code: its experts live in host RAM for the greater part
_FROM_422B: Dict[str, str] = {
    "FLLIPER_FORMHP_LEND_ROWS": "0",
    "FLLIPER_FORMHP_KVINDEX_ELASTIC": "0",
    "FLLIPER_FORMHP_PFHYB_RESCUE_EARLY": "0",
    "FLLIPER_FORMHP_PFBAL_BEST_RT": "0",
    "FLLIPER_FORMHP_CHUNK_NEED_FIXED_PART": "0",
    "FLLIPER_FORMHP_EXTERNAL_FLOOR_DROP": "0",
    "FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS": "2048",  # missing: a prompt with 3 100 to 4 000 new tokens, the time of its pass
    "FLLIPER_FORMHP_CHUNK_SERIES_WIDTH": "0",  # missing: a prompt of 200 000 tokens, the width of its pieces and the least free memory of the 5090
    "FLLIPER_FORMHP_PFBAL_PEER_WORK": "0",
    "FLLIPER_FORMHP_PF_LEVEL": "0",            # missing: experts in host RAM beside a start of its own, then follow-up questions of 100 to 1 000 new tokens on / off / on: the time of the pass (FORMHP-PFLEVEL), right answers
    "FLLIPER_FORMHP_COPY_GATE": "0",           # missing: a prompt of 200 000 tokens whose passes stream experts, on / off / on: the time of a pass, the way the log names behind FORMHP-COPY-GATE, right answers
    "FLLIPER_FORMHP_CHUNK_WHOLE_REST": "0",    # missing: prompts a little longer than a pass of the plan line's width: the passes they take, the 5090's least free memory
    "FLLIPER_FORMHP_STAGED_KEEP": "0",         # missing: a prompt of 60 000 tokens with a V100 among the partner cards, off / on / off: pending_last of FORMHP-PF-LAYERMEM, the time of a pass, right answers
    "FLLIPER_FORMHP_PEER_RING_AIR_MIB": "624",  # missing: experts in host RAM, then a prompt of 60 000 tokens with 624, 100 and 624 again: the experts a window streams over each partner card, its least free memory, the time of a pass
    "FLLIPER_FORMHP_STAY_RESIDENT": "0",       # missing (start): a start with it on, on a host short of RAM: the first token of a question behind a pause of some minutes, the RAM the front holds
}

#: from the 95B's line, generic code
_FROM_95B: Dict[str, str] = {
    "FLLIPER_FORMHP_WIDE_ROUND": "0",
    "FLLIPER_FORMHP_OUTPUT_FIRST": "0",
    "FLLIPER_FORMHP_IDLE_CHECK_AFTER_MS": "0",
    "FLLIPER_FORMHP_ROW_SAMPLER": "0",
}

#: new, and run on the cards with none of the three yet
_NEW: Dict[str, str] = {
    "FLLIPER_FORMHP_ZC_BESIDE": "0",                   # missing (start): a start with it on (FORMHP-ZC-BESIDE ON): host_zc_ms of FORMHP-GRAPHCLOCK falls to about nothing, the time of a round, right answers with experts in host RAM
    "FLLIPER_FORMHP_RAM_SHARE": "0",                   # missing: a start with 1 and experts in host RAM (the switch file turns no start with 0 on): right answers, the time of a round, how many experts a layer each partner card takes
    "FLLIPER_FORMHP_PARTNER_LEND": "0",                # missing (start): a start with it on, a wide prompt behind the first give-back: its passes keep their width; then ten minutes of decoding and prompts, the partner cards' least free memory
    "FLLIPER_FORMHP_ROOM_VA": "0",                     # missing: prompts of 1 500 to 72 000 tokens, off, on with the next line off, both on, turned in the switch file while nothing runs: room_ms and the time of the return, the same widths, the main card's least free memory; with all sessions the pages_missing of the grow's line
    "FLLIPER_FORMHP_ROOM_VA_NEED": "0",                # missing: the same run
    "FLLIPER_FORMHP_SHORT_REST": "0",                  # missing: follow-up questions of up to 128 new tokens beside a running answer and alone: fit_ms of FORMHP-PFGAP, the least free memory of the main card
    "FLLIPER_FORMHP_SAME_AGAIN": "0",                  # missing: a prompt of 200 000 tokens off / on / off in the switch file: fit_ms and room_ms of FORMHP-PFGAP, the same widths, the main card's least free memory, the time of the prompt
    "FLLIPER_FORMHP_SEATPUT_BLOCKS": "0",              # missing: its card probe, then a prompt of 30 000 tokens with auto, 0 and auto again: the time of a piece, right answers
    "FLLIPER_FORMHP_PF_OWN": "0",                      # missing: a prompt of 200 000 tokens with auto, 0 and auto again: the time of a piece (the line FORMHP-PF-OWN says what each number took)
    "FLLIPER_FORMHP_PF_RELIEF_COLD_FROM": "0",         # missing: questions of 200 to 3 000 new tokens with some hundred experts in host RAM, 128 / 0 / 128: the time of a pass, cold_given= in FORMHP-PFOVERLAP, right answers
    "FLLIPER_FORMHP_STAGE_WHEN_USED": "0",             # missing: a start with it on: no line "booked from here on" (422B: one, at once), the least free memory of the 5090 beside a prompt of 200 000 tokens
    "FLLIPER_FORMHP_FIRST_TOKEN_AT_ONCE": "0",         # missing: twenty short questions one after the other on / off / on / off: ttft_ms of FORMHP-REQ-DONE, right answers, no line KV-FREE-TRAIL or MAMBA-SLOT-OOR
    "FLLIPER_FORMHP_V100_BYTES_S": "0",                # missing: 60 in the switch file while sessions decode and experts are exchanged: FORMHP-V100-HOLDS says "0 differ", the time of a round as before; the 95B once it has its V100s
    "FLLIPER_FORMHP_PEER_LINK_PROBE": "0",             # missing (start): the lines FORMHP-PEER-LINK rank 3 / 4 with the rates of a copy test, and the class prices at them in the plan's line FORMHP-CLASS-COST
    "FLLIPER_FORMHP_SEEN_THERE": "0",                  # missing: some minutes of decoding with 1 session and with all of them, off / on / off: rtt_waited_share of FORMHP-GRAPHCLOCK falls well below 1.00, the time of a round stays; then a start, whose plan is made with the new prices: the time of a round
    "FLLIPER_FORMHP_CLASS_COST_STARTS": "0",           # missing: two starts in a row with it on and the V100s in: the plan's line FORMHP-CLASS-COST says "slope over n starts", the split between the V100s stays from start to start
    "FLLIPER_FORMHP_FILL_KEEP": "0",                   # missing: prompts one right behind the other with all sessions, off / on / off in the switch file: the lines FORMHP-FILL-KEEP say that most of what a stopped fill copied stays on the card, the experts on the 5090 beside a decode, right answers
    "FLLIPER_FORMHP_SEND_WINDOW": "0",                 # missing: questions of 100 to 1 000 new tokens and a prompt of 200 000: the time of a pass and of its put sections (FORMHP-PFPY), right answers
    "FLLIPER_FORMHP_STAGED_FLAG_CALLBACK": "0",        # missing: a prompt of 60 000 tokens with a V100 among the partner cards, off / on / off in the switch file: the line FORMHP-STAGED-WORD on, the time of a pass, right answers
    "FLLIPER_FORMHP_STAGED_ROWS_DIRECT": "0",          # missing: the same run
    "FLLIPER_FORMHP_PF_OVERLAP_LOGPROB": "0",          # missing: prompts of 14 000 and 33 000 tokens whose probabilities are asked for, with 1 in the switch file: mode=wavefront in FORMHP-PFOVERLAP, the same probabilities, no pass over its post
}

#: read by the 95B's code alone, or by both Mistrals' and run with the 422B already (the weights' pool: only a server without a memory saver asks, the Qwen's expert rows are mapped through its own)
_ML5_ONLY: Dict[str, str] = {
    "FLLIPER_FORMHP_WEIGHTS_OWN_POOL": "1",            # missing (start): a start with 0: the line "of empty blocks back to the driver", the experts the plan puts on the 5090, its least free memory beside a prompt of 200 000 tokens
    "FLLIPER_ML5_EXPERTS_PREFILL_KERNEL": "marlin",    # missing: its card probe, then prompts of 60 000 and 200 000 tokens with auto and marlin in turn: the time of the prompt, not of the kernel
}

#: what waits for the 422B's measurement alone. LEND_ROWS_REST: only a start asks for it that lends the 5090's idle memory to more experts (FLLIPER_FORMHP_LEND_ROWS). Off: a decode leaves the ledger's runtime line and the exchange's staging room free, a
#: pass the plan line. The soft line and the partner cards' hard line: measured on the 95B, on there since: no pass ran out of memory, 1.2 and 0.7 s less for 220 745 tokens, as long for 141 633, nothing of a pass unbooked
_ML5_EXL3_ONLY: Dict[str, str] = {
    "FLLIPER_FORMHP_LEND_ROWS_REST": "0",              # missing: ten minutes of decoding and a prompt of 200 000 tokens on / off / on: the levels lent (FORMHP-LEND-ROWS REST names both figures), the least free memory of the 5090
    "FLLIPER_FORMHP_LEND_PAUSE": "0",                  # missing: ten questions of 1 000 to 5 000 new tokens in one conversation, off / on / off: the time to the first token, the lines FORMHP-LEND-ROWS GIVE-BACK (in front of a pass or "nobody writes")
    "FLLIPER_FORMHP_SOFT_LINE": "0",                   # missing: a prompt of 200 000 tokens and twenty follow-up questions, off / on / off: the width of the passes (soft-line in FORMHP-CHUNK-FIT), the 5090's least free memory
    "FLLIPER_FORMHP_PEER_ROOM_HARD_LINE": "0",         # missing: the same prompt, off / on / off: the width of its pieces, what each partner card is asked for and gives, its least free memory
}

#: read by the Qwen's code alone, or waiting for its measurement alone
_QWEN_ONLY: Dict[str, str] = {
    "FLLIPER_FORMHP_SHORT_READ": "0",                  # missing: a start with WIDE_ROUND=1; its wide round behind more than 131 072 tokens with two seats against the pass, no FORMHP-KVSTREAM OVERFLOW; then the first token off / on / off. With one session it was 785 ms a turn instead of 878
    "FLLIPER_FORMHP_KVS_AHEAD_GATHER": "0",            # measured on it, off and on: it takes hold, and a prompt of 233 000 tokens takes as long
    "FLLIPER_FORMHP_KV_FEW_PIECES": "0",               # missing: a start with it on and half an hour of agents' work: the share of wide passes deeper than 40 000 tokens whose keys and values did not come ahead (0.56 without it)
    "FLLIPER_FORMHP_HEAT_FEED_EVERY": "0",             # missing: some minutes of decoding with a repetition penalty (its rounds are launched one by one): the exchange's moves a minute, the time of a round. The 95B has been measured
    "FLLIPER_FORMHP_RAM_FAR": "0",                     # missing: experts in host RAM, ten minutes of decoding off / on / off in the switch file: the line FORMHP-RAM-FAR ON (none = every row of it is registered, and it changes nothing), the time of a round, right answers
}

#: on for the Mistral models, which had it first
_NEW_TO_THE_QWEN: Dict[str, str] = {
    "FLLIPER_FORMHP_GRAMMAR_OVERLAP": "0",             # missing: twenty answers held to a JSON schema and some forced tool calls, alone and with all seats taken, on / off / on / off in the switch file: the time of a round, every answer valid, the same ones without a temperature
    "FLLIPER_FORMHP_CXXLOOP_GRAMMAR": "0",             # missing: the same answers with the overlap on and this on / off / on / off: the time of a round, dflash_mask_rounds= in the line FORMHP-CXXLOOP stage=tail above 0
}

#: .. and what a model has run with since, as good or better: there these have the code's default again, whatever a group above says. The groups keep their line for the models that still wait.
#: The 95B, 26.12.2026: a start with all of them at once against one with the lines above. Every answer right, no error, no pass over its post; one session and eight as fast, a question of 300 tokens 132 ms instead of 147, of
#: 3 000 tokens 307 instead of 322, the planning of a pass 7.5 ms instead of 20 (names without FLLIPER_)
#: PF_OVERLAP_LOGPROB there: ten answers beside a second session read again with probabilities, none different; 104 passes in ranges held 3 193 MiB at the most, in one piece 3 832 where 3 522 are booked
#: The Qwen, 26.12.2026, one by one and then all at once, every answer right: FILL_KEEP, prompts of 3 000 tokens one right behind the other 770 ms to the first token instead of 1 282 (they no longer go in two passes);
#: SAME_AGAIN, the planning of a piece 2.2 ms instead of 13.3; SHORT_REST, of a short question 13 instead of 25; FIRST_TOKEN_AT_ONCE, the first token 9 ms earlier, beside seven that write 25; PEER_PLAIN_ROUND, a round of
#: eight sessions 33.0 ms instead of 34.0; PF_OVERLAP_LOGPROB, 42 passes in ranges. On for it without a line in this list: PEER_PLAIN_ROUND and DRAFT_VOCAB (a round 2 to 3 % shorter, as many tokens a round)
_MEASURED: Dict[str, Tuple[str, ...]] = {
    QWEN: (
        "FORMHP_FILL_KEEP", "FORMHP_FIRST_TOKEN_AT_ONCE", "FORMHP_PEER_LINK_PROBE", "FORMHP_PF_OVERLAP_LOGPROB", "FORMHP_SAME_AGAIN", "FORMHP_SEND_WINDOW", "FORMHP_SHORT_REST",
    ),
    ML5: (
        "FORMHP_AHEAD_COPY", "FORMHP_BF16_ROWS", "FORMHP_CHUNK_NEED_FIXED_PART", "FORMHP_CLASS_COST_STARTS", "FORMHP_COLD_BESIDE", "FORMHP_COPY_GATE", "FORMHP_DOOR_EARLY", "FORMHP_DRAFT_TAIL",
        "FORMHP_EDIT_READERS", "FORMHP_EXTERNAL_FLOOR_DROP", "FORMHP_FIRST_TOKEN_AT_ONCE", "FORMHP_FLAG_VIEW", "FORMHP_FRONT_QUICK", "FORMHP_GDN_ASIDE", "FORMHP_KVINDEX_ELASTIC", "FORMHP_KVS_MANY",
        "FORMHP_KVS_ROLL", "FORMHP_KV_RESERVE_RELEASE_SHARE", "FORMHP_LAND_BOOK_ASK", "FORMHP_LIVE_AUDIT_SLICE", "FORMHP_MOVE_FIRST", "FORMHP_MTP_RING_CELLS", "FORMHP_PARTNER_LEND",
        "FORMHP_PEER_CARDCLOCK", "FORMHP_PEER_COLD_PASS", "FORMHP_PEER_LINK_PROBE", "FORMHP_PFBAL_BEST_RT", "FORMHP_PFBAL_PEER_WORK", "FORMHP_PFGRAPH_MIN_GAIN",
        "FORMHP_PFHYB_RESCUE_EARLY", "FORMHP_PFLINE", "FORMHP_PFPOOL_BOOT_SEED", "FORMHP_PF_LEVEL", "FORMHP_PF_OVERLAP_LOGPROB", "FORMHP_PF_OVERLAP_MIN_RANGE_ROWS", "FORMHP_PF_RANGES_PROBE_EVERY", "FORMHP_PF_RELIEF_COLD_FROM",
        "FORMHP_PF_RELIEF_HALVES", "FORMHP_PF_RELIEF_OVERLAP", "FORMHP_PF_RELIEF_SIT_OUT", "FORMHP_PF_RELIEF_SIT_OUT_COLD_N", "FORMHP_PF_RELIEF_SIT_OUT_PART", "FORMHP_PF_RELIEF_TELL",
        "FORMHP_PF_RELIEF_TWO", "FORMHP_PF_RELIEF_WANT_COLD", "FORMHP_POOL_REBUILD", "FORMHP_PREPARE_NOSYNC", "FORMHP_PROMO_EVEN", "FORMHP_QSA_PROMPT", "FORMHP_RAM_SHARE", "FORMHP_ROPE_HOST",
        "FORMHP_ROPE_ROWS", "FORMHP_ROPE_ROWS_PROMPT", "FORMHP_ROUND_END", "FORMHP_SAME_AGAIN", "FORMHP_SCHED_CORE_LEAVE", "FORMHP_SEAT_NEXT_PASS", "FORMHP_SEAT_ROWS", "FORMHP_SEAT_ROWS_FETCH",
        "FORMHP_SEEN_THERE", "FORMHP_SELECTOR_ACCEPT", "FORMHP_SEND_WINDOW", "FORMHP_SHORT_REST", "FORMHP_SMALL_PASS_ROOM", "FORMHP_STAGED_KEEP", "FORMHP_STATE_ONLY_READ", "FORMHP_STAY_RESIDENT",
        "FORMHP_TAILCLOCK", "FORMHP_TAIL_QUICK", "FORMHP_TO_HOST_PUSH_MIXED", "FORMHP_TWINS", "FORMHP_V100_BYTES_S", "FORMHP_V100_MEND", "FORMHP_V100_ONE", "FORMHP_ZC_BESIDE", "MAMBA_SLOT_ZERO_FILL",
        "ML5_LN_FUSED", "QSA_TOPK_SAMPLE_FROM",
    ),
    ML5_EXL3: (
        "FORMHP_RAM_SHARE",
    ),
}

DEFAULTS: Dict[str, Dict[str, str]] = {
    QWEN: {
        **_NEW,
        **_QWEN_ONLY,
        **_NEW_TO_THE_QWEN,
        **_FROM_95B,
        **_FROM_422B,
        "FLLIPER_FORMHP_V100_BYTES_S": "60",            # its experts change the form on their way to and from a V100 (formhp_card_reform): every home there is held against its record within a minute. Behind a start with "0 differ" and rounds as long as before this line goes (the code's 7200)
        "FLLIPER_FORMHP_PFGRAPH_BUCKETS": "96,128",     # recorded passes: ten of its twelve last starts kept these two, a wider one never saved more than 4.3 ms a pass and took the room of experts. The plan books what they hold
        "FLLIPER_FORMHP_PROMO_PRICE_MS": "0",           # an exchange has no price of its own (with a V100 in the chain it has none anyway)
        "FLLIPER_FORMHP_WINDOW_ONE_UPTO": "64,22,22",   # the borders its starts chose until the race got a decode round's load: the one kernel on the 5090, the old chain from 23 rows on on the 3080s. Goes when both ways have been held against each other at 23 to 64 rows on every card: the race decides again
        "FLLIPER_FORMHP_PF_RELIEF_FROM_ROWS": "4097",   # measured on it: from two pieces on, a pass of 2 049 to 4 095 rows left both V100s out and took 790 ms instead of 585; one V100 alone out was not measured there. A run moves it by its own passes
    },
    ML5: {
        **_NEW,
        **_ML5_ONLY,
        **_FROM_QWEN,
        **_FROM_QWEN_V100,
        **_FROM_422B,
        "FLLIPER_FORMHP_HEAT_FEED_EVERY": "0",          # measured on it, 8 and 0 in turn: a round takes 8.05 ms instead of 7.71 with one session, 19.33 instead of 18.86 with eight. The placement runs after the last few rounds: twice the experts moved, and a round beside a move is a slower one
    },
    ML5_EXL3: {
        **_NEW,
        **_ML5_EXL3_ONLY,
        **_FROM_QWEN,
        **_FROM_QWEN_V100,
        **_FROM_95B,
        "FLLIPER_FORMHP_SHORT_READ": "0",
        # what the 95B and the Qwen took from each other since the 422B's line left them (22.12.2026)
        "FLLIPER_FORMHP_PROMO_RULE": "looks",           # measured there: the estimate brings hardly an expert up from RAM (28.2 against 34.6 tok/s)
        "FLLIPER_FORMHP_PEER_PLAIN_ROUND": "0",         # some of its experts always lie in host RAM: the round without the kernels for them would be recorded and never run
        "FLLIPER_FORMHP_BUFSWAP_BATCH": "0",
        "FLLIPER_FORMHP_BUFSWAP_DIRECT_ONLY": "0",
        "FLLIPER_FORMHP_BUFSWAP_PREFILL_XCHG": "1",     # between two pieces of a long prompt, too: its topic's experts come out of RAM once, not for every piece
        "FLLIPER_FORMHP_COLD_PLAN_FIRST": "0",
        "FLLIPER_FORMHP_L2PF_AT_TAIL": "0",
        "FLLIPER_FORMHP_BRANCH_FIRST": "0",
        "FLLIPER_FORMHP_WINDOW_ONE": "0",
        "FLLIPER_FORMHP_PEER_OWN_PRECISION": "0",
        "FLLIPER_FORMHP_SHORT_PASS": "0",
        "FLLIPER_FORMHP_SEATS_PASS_WAIT_MS": "0",
        "FLLIPER_FORMHP_SEAT_REASK_S": "0",
        "FLLIPER_FORMHP_PF_OVERLAP_TURN": "0",
        "FLLIPER_FORMHP_STREAM_RESERVE": "0",
        "FLLIPER_FORMHP_PFGAP_WHERE": "0",
        "FLLIPER_ML5_WINDOW_RANK": "0",
        "FLLIPER_ML5_DRAFT_FORK": "0",
        "FLLIPER_ML5_DVOCAB_SCREEN_KERNEL": "q8",       # (its draft head is packed and screens nothing today: the kernel it would take with another head is the one it had)
        "FLLIPER_ML5_INDEX_ROWS": "0",
        "FLLIPER_ML5_TOPK_FLASHINFER": "0",
    },
}
#: .. and what a model takes over from the others with its next start, all of it at once, as the 95B did on 26.12.2026: a new function is on until a measurement speaks against it. For the 422B, 27.12.2026: these
#: lay switched off although they had proved themselves on the 95B; a long conversation paid 5 ms a decode round for the search of its keys alone. Still off, each for a reason: the round without kernels for host
#: RAM (it has experts there), the wide round and the short pass (SHORT_READ=0), the exchange's batches (its exchange works with host RAM too), the drafter's ring in int8 and the partners' own precision (they change
#: numbers and want their own measurement). ``FLLIPER_FORMHP_TAKEN_OVER=0`` = the lines above as they were, a way back in one word
_TAKEN_OVER: Dict[str, Tuple[str, ...]] = {
    ML5_EXL3: (
        "FORMHP_AHEAD_COPY", "FORMHP_BRANCH_FIRST", "FORMHP_CLASS_COST_STARTS", "FORMHP_COLD_BESIDE", "FORMHP_DOOR_EARLY", "FORMHP_DRAFT_TAIL", "FORMHP_EDIT_READERS",
        "FORMHP_FIRST_TOKEN_AT_ONCE", "FORMHP_FLAG_VIEW", "FORMHP_FRONT_QUICK", "FORMHP_GDN_ASIDE", "FORMHP_IDLE_CHECK_AFTER_MS", "FORMHP_KVS_MANY", "FORMHP_KVS_ROLL",
        "FORMHP_KV_RESERVE_RELEASE_SHARE", "FORMHP_L2PF_AT_TAIL", "FORMHP_LAND_BOOK_ASK", "FORMHP_LEND_ROWS_REST", "FORMHP_LIVE_AUDIT_SLICE", "FORMHP_MOVE_FIRST", "FORMHP_PEER_CARDCLOCK",
        "FORMHP_PEER_COLD_PASS", "FORMHP_PEER_LINK_PROBE", "FORMHP_PEER_ROOM_HARD_LINE", "FORMHP_PFGAP_WHERE", "FORMHP_PFGRAPH_MIN_GAIN", "FORMHP_PFLINE", "FORMHP_PFPOOL_BOOT_SEED",
        "FORMHP_PF_OVERLAP_LOGPROB", "FORMHP_PF_OVERLAP_TURN", "FORMHP_PF_RANGES_PROBE_EVERY", "FORMHP_POOL_REBUILD", "FORMHP_PREPARE_NOSYNC", "FORMHP_PROMO_EVEN", "FORMHP_QSA_PROMPT",
        "FORMHP_ROPE_HOST", "FORMHP_ROPE_ROWS", "FORMHP_ROPE_ROWS_PROMPT", "FORMHP_ROUND_END", "FORMHP_ROW_SAMPLER", "FORMHP_SAME_AGAIN", "FORMHP_SCHED_CORE_LEAVE", "FORMHP_SEATS_PASS_WAIT_MS",
        "FORMHP_SEAT_NEXT_PASS", "FORMHP_SEAT_REASK_S", "FORMHP_SEAT_ROWS", "FORMHP_SEAT_ROWS_FETCH", "FORMHP_SEEN_THERE", "FORMHP_SELECTOR_ACCEPT", "FORMHP_SEND_WINDOW", "FORMHP_SHORT_REST",
        "FORMHP_SMALL_PASS_ROOM", "FORMHP_SOFT_LINE", "FORMHP_STATE_ONLY_READ", "FORMHP_STREAM_RESERVE", "FORMHP_TAILCLOCK", "FORMHP_TAIL_QUICK", "FORMHP_TOOK_PRICE", "FORMHP_TO_HOST_PUSH_MIXED", "FORMHP_TWINS",
        "FORMHP_V100_BYTES_S", "FORMHP_V100_MEND", "FORMHP_V100_ONE", "FORMHP_WINDOW_ONE", "MAMBA_SLOT_ZERO_FILL", "ML5_INDEX_ROWS", "ML5_LN_FUSED", "ML5_TOPK_FLASHINFER",
        "QSA_TOPK_SAMPLE_FROM", "ML5_WINDOW_RANK",
    ),
}


def taken_over(family: str, env: Mapping[str, str]) -> Tuple[str, ...]:
    """The names that have the code's default again in this start, as the environment's names."""
    if str(env.get("FLLIPER_FORMHP_TAKEN_OVER", "") or "1").strip().lower() in ("0", "false", "off", "no"):
        return ()
    return tuple("FLLIPER_" + n for n in _TAKEN_OVER.get(family, ()))


for _model, _names in _MEASURED.items():
    for _name in _names:
        del DEFAULTS[_model]["FLLIPER_" + _name]               # (a name that is in no group of the model is a slip: KeyError)


#: main-1224: switches that must be OFF in this state of the code, and why. A start that has one of them on ends before anything is loaded (:func:`refuse_unsafe`). Goes with the fix it names.
REFUSED: Dict[str, str] = {}

#: .. and two that do not go together, for these models: one of them has to be 0. A start with both ends as early, instead of going on without what was asked for and a warning a quarter of an hour later
REFUSED_BESIDE: Tuple[Tuple[Tuple[str, ...], str, str, str], ...] = (
    ((QWEN,), "FLLIPER_FORMHP_WIDE_ROUND", "FLLIPER_FORMHP_ONE_PIECE",
     "the wide round takes the rows in which the check of all seats keeps its updates as the rows of one request, and where the states of a seat lie in one piece these rows do not follow one another: it cannot be recorded"),
)


def _on(env: Mapping[str, str], name: str) -> bool:
    return str(env.get(name, "") or "1").strip().lower() not in ("0", "false", "off", "no")


def refuse_unsafe(model_dir: Any, env: Optional[MutableMapping[str, str]] = None) -> None:
    """Behind :func:`publish`, in the process that starts the server: raises for a switch of :data:`REFUSED` that is on, and for two of :data:`REFUSED_BESIDE` that are -- by the start's environment or by the code's default."""
    env = os.environ if env is None else env
    if str(env.get("FLLIPER_FORMHP", "") or "").strip().lower() not in ("1", "true", "yes", "on"):
        return
    family = family_of(model_dir)
    if family is None:
        return
    for name, why in REFUSED.items():
        if _on(env, name):
            raise ValueError(f"{MARK} model={family}: this start is refused, {name} is on: {why}.")
    for models, name, beside, why in REFUSED_BESIDE:
        if family in models and _on(env, name) and _on(env, beside):
            raise ValueError(f"{MARK} model={family}: this start is refused, {name} and {beside} are both on, one of them has to be 0: {why}.")


def family_of(model_dir: Any) -> Optional[str]:
    """The table's name for the checkpoint in ``model_dir``; None = another model (or no readable checkpoint): the code's defaults."""
    from flliper.srt.configs.mistral_large_5 import read_params

    params = read_params(model_dir)
    if params is not None:
        return ML5_EXL3 if str((params.get("quantization_config") or {}).get("quant_method") or "").lower() == "exl3" else ML5
    try:
        with open(os.path.join(str(model_dir or ""), "config.json"), encoding="utf-8") as fh:
            archs = (json.load(fh) or {}).get("architectures") or []
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    return QWEN if any(str(a).startswith("Qwen4Exp") for a in archs) else None


def publish(model_dir: Any, env: Optional[MutableMapping[str, str]] = None, planning: bool = False) -> Dict[str, str]:
    """The model's own values into ``env`` (this process's) for every switch the start named no value for. -> what was set. Idempotent; nothing outside Form B (``planning``: the caller plans a Form B start)."""
    env = os.environ if env is None else env
    if not planning and str(env.get("FLLIPER_FORMHP", "") or "").strip().lower() not in ("1", "true", "yes", "on"):
        return {}
    family = family_of(model_dir)
    if family is None:
        return {}
    over = taken_over(family, env)
    done = {k: v for k, v in DEFAULTS[family].items() if k not in over and not str(env.get(k, "") or "").strip()}
    env.update(done)
    if done and not planning:
        named = sorted(k for k in DEFAULTS[family] if k not in done and k not in over and env[k] != DEFAULTS[family][k])
        logger.info("%s model=%s: %d switches at what this model was measured with, not at the code's default (%s)%s", MARK, family, len(done), " ".join(f"{k[8:]}={v}" for k, v in sorted(done.items())),
                    f"; the start says otherwise for {', '.join(f'{k[8:]}={env[k]}' for k in named)}" if named else "")
    if over and not planning:
        logger.info("%s model=%s: %d switches taken over from the other models, at the code's default (FLLIPER_FORMHP_TAKEN_OVER=0 = as before): %s", MARK, family, len(over), " ".join(k[8:] for k in over))
    return done


@contextlib.contextmanager
def published(model_dir: Any) -> Iterator[Dict[str, str]]:
    """The model's values while the block runs, then the environment as it was. For a process that only PLANS a start (the launcher's plan in front of the server, the offline planner): it reckons with what
    the ranks will reckon with and hands nothing on -- the server publishes for itself and says so in its own log."""
    before = {k: os.environ.get(k) for d in DEFAULTS.values() for k in d}
    done = publish(model_dir, planning=True)
    try:
        yield done
    finally:
        for k in done:
            if before[k] is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = before[k]
