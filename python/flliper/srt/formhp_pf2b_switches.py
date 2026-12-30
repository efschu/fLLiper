# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-switches-1123 (86): the PF2b switches of a RUNNING server, changed from a file -- no boot per variant.

Measured that afternoon: 8 device runs in 5.4 h, ~40 min a run (build 3, boot 11, the stable image back 10-25), 3-4 min of it measuring; one run
tried ONE change, and nearly everything varied was an environment switch read at its call (piece size, room cache, the ring's candidates, the buffer, the cut).

A JSON object in ``FLLIPER_FORMHP_PF2B_SWITCH_FILE`` (default ``/var/lib/htsglang/evidence/pf2b-switches.json`` -- the evidence folder every rank's
container shares with the host): ``{"FLLIPER_FORMHP_PF2B_PIECE_ROWS": "8192", "FLLIPER_FORMHP_PF2B_ROOM_CACHE": "0", "label": "variant 3"}``.
Only names beginning with ``FLLIPER_FORMHP_PF2B_`` are taken (anything else is named and ignored; ``label`` is the line's label). A small thread in every
process looks at the file twice a second and applies it when it changed: a named switch is set in ``os.environ``, a switch that is no longer named gets its
BOOT value back (also when the file is gone). One line per change: ``FORMHP-PF2B-SWITCHES ...``. What a module read once at its import or at the boot (the
ring's size, the stage cards of the forced test) does not follow -- named in the test script's notes. An empty FILE env = no thread.

Change the file only while no episode runs: a switch read in the middle of an episode sees the new value.

formhp-pf2b-forcelapse-1130 (409): a FORCE named by the file (``FLLIPER_FORMHP_PF2B_FORCE_FIRST_N`` > 0) is a TEST's force and ends by itself.
30.11.: a measuring tool set FORCE_FIRST_N=5000, the server crashed under it, the tool died without putting the file
back -- and the file outlives a boot. Two boots ran forced without anyone asking for it: 20 forced episodes, 15 requests ended
ABORTED ("FORMHP-PF2B-RUN WIDE-REFUSED rows=63424 ... requests=1 aborted": a forced request a stage pass cannot carry never falls back to
today's path), one more crash ("DenseReloadFailed" behind forced episode 5).
Now the file's force counts as 0 -- the other switches of the file stand -- when
  * the file was written BEFORE this process started (the force of another boot), or
  * the file is older than ``FLLIPER_FORMHP_PF2B_SWITCH_FORCE_TTL_S`` (default 1800 s; 0 = no limit), or
  * the file's own ``"valid_until"`` (epoch seconds, the tool's dead-man's time) has passed.
One line when that happens: ``FORMHP-PF2B-SWITCHES ... FORCE NOT TAKEN``. A tool that wants the force longer writes the file again.
``FLLIPER_FORMHP_PF2B_SWITCH_FORCE_LAPSE=0`` = as before (a force stands as long as the file names it). A FORCE of the BOOT environment is
not touched: that is the start chain's business.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-SWITCHES"
FILE_ENV = "FLLIPER_FORMHP_PF2B_SWITCH_FILE"
DEFAULT_FILE = "/var/lib/htsglang/evidence/pf2b-switches.json"
PREFIX = "FLLIPER_FORMHP_PF2B_"
#: line l3 (G4): the disk tier's runtime switches (FORMHP-L3D: _PERSIST / _RESTORE ...) ride the same file -- A/B without a boot
PREFIXES = (PREFIX, "FLLIPER_FORMHP_L3D_")
#: pd63 (the wavefront on / off in ONE boot for v100's Marlin question): exactly these names besides the prefixes --
#: FLLIPER_FORMHP_PF_OVERLAP (formhp_pf_overlap.enabled() reads it at every prefill chunk), not its _MEMTRACE relative; _A_CHUNKS since nemochonk-1223 (a_chunks reads it at every cut, the
#: cuts are the host's alone): how long the partners wait for a layer's first request, 2 / 3 / 4 sub-chunks in ONE boot; 0 = the rule
#: nemochonk-1222 (experten): what the running expert exchange costs the decode, A/B in ONE boot -- FLLIPER_FORMHP_PLACER_LINE_S (formhp_placer.line_only_s
#: reads it at every hand-over; 0 = a full plan at every exchange commit, as before)
#: and FLLIPER_FORMHP_BUFSWAP_XCHG_HOLD=1 (formhp_bufswap_exec._xchg_measure_hold): the heat exchange held for one arm of a measurement
#: nemochonk-1222 (v100, plan Punkt 9): the prompt arena -- FLLIPER_FORMHP_KVS_ARENA (formhp_kvstream.arena_on reads it at every pass's
#: admission; "0" frees an idle arena and the pass stages from the host copy as before): on / off in the SAME boot, alternating runs
#: and FLLIPER_FORMHP_HEAT_RING=1 (formhp_graph_window.heat_ring_on): every round's lookups reach the placement although the host is a round ahead
#: and FLLIPER_FORMHP_PROMO_PROMPT_SEED=0 (formhp_promo.note_prompt; default 1): the exchange learns a new topic from the answer alone, as before
#: and FLLIPER_FORMHP_PROMO_RULE=looks (formhp_promo.rule_of; default estimate): the exchange ranks by Basalt's counters, as before; =start, for a measurement between
#: two arms: back to the placement and the knowledge of a fresh boot
#: and FLLIPER_FORMHP_PROMO_EVEN=0 (formhp_promo.evenly, every scan): of two equally fast cards the first is served first, as before
#: and FLLIPER_FORMHP_SWAP_VICTIM_PREFILL_W (formhp_swap_cascade.victim_prefill_w, read at every call; default 0.1): how much the prompt just read weighs when the 5090's
#: lent places are filled again behind a prefill (K/V-elastic boots, the Qwen chain) -- the number is to be measured there
#: and FLLIPER_FORMHP_GRAMMAR_OVERLAP (speculative/spec_grammar_overlap.on; default 1): a constrained decode batch keeps the scheduler's overlap; "0" = given up, as before
#: and FLLIPER_FORMHP_CXXLOOP_GRAMMAR (speculative/formhp_cxx_tail.grammar_on, every constrained round; 1): "0" = the end of such a round runs in Python
#: and FLLIPER_FORMHP_FLIP_RECORD_STREAM=0 (formhp_swap_cascade.record_stream_on): the switch record behind the compute stream's work, as before
#: nemochonk-1222 (v100, FP16 prefill): FLLIPER_ML5_W8A16_PREFILL_KERNEL / _FOLD / _BF16 (ml5_mxfp8.prefill_kernel reads them at every product of
#: more rows than a decode window) and its two measuring modes FLLIPER_ML5_PREFILL_SHADOW (ml5_prefill_shadow) and FLLIPER_ML5_LOGIT_TAP
#: (ml5_logit_tap): both kernels in ONE boot, on the same prompts; FLLIPER_FORMHP_PASS_PROFILE (formhp_pass_profile): the named steps of the next n passes, timed
#: nemochonk-1222 (v100, short passes): what a short prefill pass no longer pays, each on / off in ONE boot -- FLLIPER_ML5_GDP_CUT_ONCE
#: (mistral_large_5.gdp_cut_once_on, a pass with anchors), FLLIPER_FORMHP_PF_RAM_ASK and _PF_SMALL_EVERY (formhp_worker_forward, every window / round),
#: FLLIPER_FORMHP_ALLOC_STAMP (formhp_side_mem.stamp_on, every width decision), FLLIPER_FORMHP_KVS_SHORT_TURN (formhp_kvstream.arena_short_turn, every
#: admission: a turn of one pass stages the cells it picks, not its whole prefix)
#: and FLLIPER_FORMHP_SHORT_READ (speculative/formhp_short_read, every prompt pass): up to so many rows behind a cached prefix go through the recorded rounds, 0 = the pass as before;
#: FLLIPER_FORMHP_SHORT_READ_CHECK=n: the next n of them run both ways and are compared, also at SHORT_READ=0 (.._CHECK_LIMIT: how many times further from the pass than the pass from itself they may lie); FLLIPER_FORMHP_SHORT_READ_WAY=own|wide: only the round's own width | only the wide round (formhp_wide_round)
#: and FLLIPER_FORMHP_FAST_INTAKE (formhp_fast_intake.on, every request): the ids of a request as one array; that module reads the file itself, the front process
#: runs no poll thread
#: FLLIPER_FORMHP_SEAT_ROWS (formhp_seat_rows, every decode round of the host): the partner cards get only their rows / every row, both in ONE boot; 2,3 = the V100s alone, as until 29.12.
#: qwen-uebertrag-1223 (q9): the prefill relief of the slow-link seats, on / off in ONE boot, apart from the wavefront's switch: FLLIPER_FORMHP_PF_RELIEF=off (no pass
#: is relieved) and FLLIPER_FORMHP_PF_RELIEF_OVERLAP=0 (only the sequential ones) -- formhp_pf_relief reads both at every pass
#: (q17) FLLIPER_FORMHP_PF_RELIEF_CPU=0 (every prefill pass): the host card computes the CPU-stage experts itself; FLLIPER_FORMHP_PF_RELIEF_WANT_COLD=0: their records are not asked for
#: FLLIPER_FORMHP_ROOM_VA=0 (formhp_room_va, every lend): the next lend unmaps as before -- a hold that stands goes back the way it came; _CHECK=1: lent experts' scales are "not a number"
#: v100-1226: FLLIPER_FORMHP_ROOM_VA_NEED=0 (formhp_room_va, every lend, pass and seat): of a lend always the topmost 1 200 MiB go to the driver; 1 = what the driver is short of for the pass that comes, nothing where it has enough
#: FLLIPER_FORMHP_COLD_PLAN_FIRST=0 (formhp_cold_stream, every wide window): the table of the next layer's streamed experts goes to the card behind them again, on the compute stream
#: FLLIPER_FORMHP_COLD_BESIDE=0 (formhp_pfexperts.takes_beside, every wide window): the streamed experts are computed in calls of their own behind the card's own tier's, as before
#: and FLLIPER_FORMHP_PFEXPERTS (formhp_pfexperts, every eager expert call of 256 rows and more): Marlin / the prompt's own expert kernel, both in ONE boot (a recorded piece keeps its kernel)
#: qwen-ruecknahme-1223 (R2, read at every pass): FLLIPER_FORMHP_SHORT_PASS=0 = a short request rides in the long prompt's next pass, as before; .._SHORT_PASS_FRAC = the share of the time its own
#: passes may take; FLLIPER_FORMHP_SEATS_PASS_WAIT_MS=0 = the pass does not wait for the seat it needs
#: FLLIPER_FORMHP_FREE_SEGMENT=1 (allocator/paged, every tree node that goes): its rows go back to the pool without a wait for the card (v100-1224, the pause between two pieces of a prompt)
#: FLLIPER_FORMHP_KV_FEW_PIECES=0 (allocator/paged, every order of pages): pages come off the front of the free list as it lies again, not in the fewest pieces
#: FLLIPER_FORMHP_HC_DOWN=0 (hc_read_prompt, every half of a prompt pass): the hyper-connections' read writes its normed copy and the down product is a kernel of its own again
#: FLLIPER_FORMHP_PFLINE=<n> (formhp_pf_line, every wide pass): one in n is marked step by step on the card's clock; 0 = none
#: FLLIPER_FORMHP_CHUNK_NEED=0 (formhp_chunk_need, every width decision): a wide pass is priced by the worst one of the boot again; FLLIPER_FORMHP_PF_OVERLAP_RANGES=<k> (range_chunks, every wide pass):
#: that many ranges, 0 = the rule
#: (q19) FLLIPER_FORMHP_PF_RELIEF_SIT_OUT_PART=0 (formhp_pf_relief, every prefill pass): where not all relieved seats can sit it out, none does
#: FLLIPER_FORMHP_CHUNK_SHORT=0 (formhp_chunk_fit.short_pass_bytes, every width decision): a pass of the decode window is priced by the formula again (~465 MiB) and room is made in front of it.
#: Who waits for a first token (formhp_kv_elastic.first_token_waits) is told whatever stands here
#: FLLIPER_FORMHP_DENSE_H=0 (layers/dense_prompt, every wide product of a prompt pass): the mixers' and attentions' projections by cuBLAS with FP32 sums again
#: FLLIPER_FORMHP_DRAFT_TAIL=0 (formhp_draft_tail, every piece of a prompt): the draft is handed every row again, not only those of the prompt's last windows
#: FLLIPER_FORMHP_PFSEND_ASIDE=0 (formhp_exchange, a partner card, every sub-chunk): its answer is copied on the compute stream again, between two sub-chunks
#: FLLIPER_FORMHP_SEATPUT=0 (formhp_seat_put, every range of a prompt's pass): a compact seat's rows are found and packed sub-chunk by sub-chunk by the old small kernels
#: FLLIPER_FORMHP_SEATPUT_BLOCKS=<n> (formhp_seat_put, every sending): so many blocks of the 5090 write it across the bus; 0 = one for eight rows, as before; auto = the boot's choice
#: FLLIPER_FORMHP_MOVE_FIRST=0 (formhp_move_first, asked at every give): the 5090's rows go at once and their experts are fetched from the CPU stage behind it, as before
#: FLLIPER_FORMHP_AHEAD_COPY=0 (formhp_ahead_copies, every boundary): no copies of the 5090's next victims on a partner card, those that are there are forgotten
#: FLLIPER_FORMHP_FIRST_TOKEN_AT_ONCE=0 (formhp_prefill_first, every prompt pass): a pass's first token goes out behind the next iteration's planning again
#: FLLIPER_FORMHP_V100_BYTES_S=<seconds> (formhp_v100_bytes, a V100, every second): every expert at home on the card is held against his record once in that time, 60 = for a search; 0 = none is
#: FLLIPER_FORMHP_SMALL_PASS_ROOM=0 (formhp_chunk_fit.small_pass_room_mib, every time the 5090 hands spare VRAM to its experts): they take all of it again, the next question takes it back in front of its pass
#: FLLIPER_FORMHP_SOFT_LINE=0 (formhp_chunk_fit.soft_line_on, every width decision): a pass keeps the plan line's gigabyte free again -- narrower, with expert rows lent for it, the kept pool dropped for it
#: FLLIPER_FORMHP_PEER_SHORT_HALF=0 (formhp_peer_vram.short_rows, every width decision): a partner card over its line runs one page of rows again instead of what its memory carries
#: FLLIPER_FORMHP_PEER_ROOM_HARD_LINE=0 (formhp_peer_vram.widths, every width decision): a partner card is asked for room up to the plan line's gigabyte again, not for what the pass lacks
#: qwen-1224: FLLIPER_FORMHP_PF_RELIEF_SIT_OUT_COLD=0 (formhp_pf_relief, every prefill pass): all relieved seats sit a pass out whenever they can, also where that leaves cold experts with the 5090
#: FLLIPER_FORMHP_PF_RELIEF_SIT_OUT_COLD_N=<n> (formhp_pf_relief.sit_out_cold_n, every prefill pass): ... as long as they are fewer than n a layer on the average; 1 = none to speak of
#: FLLIPER_FORMHP_PF_RELIEF_HALVES=0 (formhp_pf_relief, a partner card, when its block is made: the next one behind a release): every field of the block in one piece
#: qwen-1224: FLLIPER_FORMHP_PFLINE_DUMP=<n> (formhp_pf_line, every card, at a wide pass's begin): the next n wide passes are written down mark by mark, one file a card, beside this file
#: qwen-1224: FLLIPER_FORMHP_PLE_INTAKE=0 (qwen4_exp_ple_ahead.intake_on, a request's intake and every prompt pass): the intake reads the width of the pass before, a finished question's span keeps its slot
#: qwen-1224: FLLIPER_FORMHP_PROMPT_ROWS=24576 | 32768 (formhp_piece, every width decision of a prompt pass): a prompt longer than --chunked-prefill-size is read in passes of up to that many rows; 0 = that size
#: FLLIPER_FORMHP_PF_RELIEF_SHARE=<n> (formhp_pf_relief.share_now, every layer's plan): the most experts of a layer one partner card takes over; 0 = all its block was made for at the start
#: (q18) FLLIPER_FORMHP_PF_RELIEF_TWO=0 (a partner card, every sub-chunk): the next layer's relieved experts are loaded behind the window before, not beside it
#: (q16) FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS (formhp_exchange, every prefill pass): from this many rows on the card collects by itself; 1000000000 = the host thread does, as before
#: (q14) and FLLIPER_FORMHP_PF_RELIEF_SIT_OUT=0: a relieved seat is asked for its empty answers in every sub-chunk again, instead of sitting the pass out
#: qwen-v100-1223: FLLIPER_FORMHP_HC_PROMPT (hc_read_prompt, every half of a prompt pass): today's kernels / the prompt kernels, both in ONE boot
#: and FLLIPER_FORMHP_QSA_PROMPT (qsa/prompt_rows, every attention call of a prompt pass, short ones too): 0 = today's rows kernel | 1 = the prompt kernel | auto = the faster, both in ONE boot
#: and FLLIPER_FORMHP_GDN_PROMPT (layers/gdn_prompt, every mixer of a prompt pass): today's conv, chunk rule and norm kernels / the prompt kernels, both in ONE boot
#: qwen-vorlauf-1223: FLLIPER_FORMHP_KVS_ROLL=0 (formhp_kvstream.roll_on, every width decision): every range of a wide pass stages its picks again, as before; FLLIPER_FORMHP_KVS_ROLL_AHEAD=0
#: (roll_ahead_on, every layer): the prefix comes with its layer, not ahead of it -- each against the other in ONE boot
#: v100-1226: FLLIPER_FORMHP_KVS_AHEAD_GATHER=0 (formhp_kvstream.ahead_gather_on, every layer of a wide pass): a prefix in more than 96 pieces, or in nobody knows yet how many, comes with its layer
#: qwen-mtp-1224: FLLIPER_FORMHP_MTP_PREFILL_KV=0 (speculative/formhp_mtp_prefill, asked at every prompt pass of an MTP drafter): every row of the pass
#: goes through the whole MTP layer again, not each request's last row alone. FLLIPER_FORMHP_MTP_CAP / _MTP_RULE / _MTP_CALIB (speculative/formhp_mtp_rule,
#: once a round of an MTP drafter): at most so many drafts, the threshold of the rule by their probabilities, the table at every request's end. Only where the start has recorded them (one of the three set
#: there, or FLLIPER_FORMHP_MTP_RULE_NODES=1): a round holds nothing of the rule else, and the log says so.
#: qwen-v100-1223: FLLIPER_FORMHP_GDN_ASIDE=0 (formhp_gdn_aside, at every sampled round of a run and every round of Python's): the GDN states are written in front of the draft again, by the old kernel
#: FLLIPER_FORMHP_PROBES_DROP=<any new text> (formhp_pdv100_adopt.probes_drop): what one's own test prompts left in the prefix cache is dropped at the next round
#: v100-1224: FLLIPER_FORMHP_PEER_ONE_START=0 (formhp_peer_graph, a partner card, before every round): the rounds recorded twice (FLLIPER_FORMHP_PEER_BOTH_ROWS at the boot) run their experts in today's
#: chain, not in one kernel start, and GGUF experts eight side by side (expfmt/kernel_impl/gguf_side); nothing where no round was recorded twice
#: v100-1226: FLLIPER_FORMHP_PEER_PLAIN_ROUND=0 (formhp_peer_graph, a partner card, before every round): every round runs the steps for experts in host RAM, also where the host gives this card none
#: FLLIPER_ML5_WINDOW_FORK_ARM=0 (formhp_window_fork.arm, every decode round of a boot with FLLIPER_ML5_WINDOW_FORK=ab): the graphs of the block's old order
#: FLLIPER_ML5_EXPERTS_PREFILL_KERNEL=auto | marlin | halves (ml5_experts_way.word, every window of a wide pass): the kernel of the 5090's own experts
#: FLLIPER_ML5_TOPK_SHADOW=<n>[:<text>] (ml5_topk_shadow.due, every selection step of a prefill): the next n steps select a second time with this tree's kernel, values compared exactly
#: FLLIPER_FORMHP_ARRIVED=0 (layers/moe/formhp_arrived, a partner card, at every sampled round): a 3080 or a V100 goes by a request's flag alone and no longer looks whether every byte behind it is there
#: v100-1224: FLLIPER_FORMHP_DOOR_EARLY=0 / FLLIPER_FORMHP_TAIL_QUICK=0 (layers/moe/formhp_ways, the 5090, before every round): this part of the recorded rounds goes the way of before, each by itself
#: FLLIPER_FORMHP_GC_QUIET=0 (pdflip/gc_instrument.Quiet, every round and every step without work): the garbage collector's full passes start by themselves again, wherever the process is
#: FLLIPER_FORMHP_FILL_KEEP=0 (formhp_kv_elastic.fill_keep_on, every stop of a fill and every new one): what a stopped fill has copied is thrown away again, and its order is layer by layer
#: v100-1224: FLLIPER_FORMHP_DRAFT_VOCAB=0 (speculative/formhp_draft_vocab, every consumed round): every session's draft reads the target's whole head again, in the same recording; 1 = the list (where armed)
#: qwen-v100-1223: FLLIPER_FORMHP_L2PF_MIB / _MID_MIB / _LEAD_US (formhp_l2pf.note_round, every sampled decode round): how much of a layer's weights goes into the L2 beside the wait in front of it and beside
#: its block, and how long behind the wait -- the recorded rounds read the words on the card, so amounts can be compared in ONE boot
#: nemochonk-1224: FLLIPER_FORMHP_TWINS=0 (formhp_twins.on, every admission; R2z on a Form B host without a group): two requests that share a beginning nobody has read yet read it in one pass, each for itself, as before
#: FLLIPER_FORMHP_PF_OVERLAP_LOGPROB=0 (formhp_pf_overlap.logprob_on, every wide pass that is asked for probabilities): it runs in one piece, not in overlapping ranges like every other request's
#: FLLIPER_FORMHP_PF_OVERLAP_TRACK_LISTS=0 (formhp_pf_overlap, every cut of a prompt's pass): the length and the mask of the pieces' states are read from the card again
#: FLLIPER_FORMHP_PFPOOL_OUTTRACE_EVERY=1 (formhp_pfpool, every pool pass): the allocator's history is written at every wide pass again, not at every sixteenth
#: main-1224, rules the three models differ in: FLLIPER_FORMHP_LAYERPF_ANY_GAIN (formhp_layerpf.gain_needed, every width decision): any measured gain of a wider window counts / it has to pass its bar;
#: FLLIPER_FORMHP_PF_OVERLAP_SHORT_A (formhp_pf_overlap, every cut in two): the front range is never the longer one / the cut by sub-chunks; FLLIPER_FORMHP_SEAT_NEXT_PASS (formhp_seats, every look at the
#: seats): the next pass's page is counted / the pair alone has to fit
#: nemochonk-1224: FLLIPER_FORMHP_PROBE_HEAT=1 (formhp_probes.count_on, every forward): a round that only answers a probe counts as heat again
#: FLLIPER_FORMHP_BRANCH_SMALL_PAGE=0 (turn_anchor.small_page_rides, every step of a prompt): a branching point takes the step's only track again where a page is smaller than the chunk
#: nemochonk-1224: FLLIPER_FORMHP_LAND_BOOK_ASK=1 (formhp_exchange._LandBook, every post): the landing book asks the card first, as before; FLLIPER_FORMHP_COLLECT_LEAD=<n> (formhp_collect_window, every
#: prefill round of the window way): windows the thread may be ahead; FLLIPER_FORMHP_PF_OVERLAP_TRACK_LISTS=0 and FLLIPER_FORMHP_PFPOOL_OUTTRACE_EVERY=1 (every wide pass): 84e389af51 undone
#: and FLLIPER_FORMHP_PREPARE_NOSYNC=0 (pdflip_p_overlap.prepare_nosync_on, every piece of a prompt): the blocking copies and reads while a piece is prepared
#: main-1224: FLLIPER_FORMHP_KV_VMM_LATE_RETURN=0 (kv_vmm_backing, every page that is mapped): torch's unused blocks go back at the VRAM ledger's runtime line again, not when the page does not fit
#: FLLIPER_FORMHP_LEND_HEIGHT_STAND_S=<s> (formhp_lend_rows.height_settings, every tick; 20): how long the 5090's lent rows stay at what the last prompts left standing, 0 = no such rule
#: FLLIPER_FORMHP_LEND_PAUSE=0 (formhp_lend_rows.pause_on, every tick while nobody writes): the lent levels a prompt needs go back when its first pass is about to launch, which waits for them, as before
#: FLLIPER_FORMHP_LEND_ROWS_REST=0 (formhp_lend_rows, every tick and in front of every pass): the plan line's gigabyte stays free beside lent expert rows again, not what passes and decodes were seen to take
#: v100-1224: FLLIPER_FORMHP_V100_ROWS_AT_ONCE=0 (formhp_arena_1cat.V100Ingest.sync_g2l, every record of an exchange on a V100): every layer the record names is written again, one expert after the other,
#: and with GGUF or EXL3 experts the round waits for the copies, too
#: v100-1224: FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS=<rows> (formhp_pf_overlap.min_range_rows, every prefill pass): the fewest rows the second part of a pass may have for the cards to work on two parts
#: at once; -1 = half an exchange sub-chunk (1 024), 2048 = a whole one (4 095 rows one part behind the other)
#: nemochonk-422b-1224: FLLIPER_FORMHP_CHUNK_SERIES_WIDTH=0 (formhp_chunk_fit._series_width, every piece of a long prompt behind its first): a piece inside the kept pass pool keeps the plan line's gigabyte free again
#: nemochonk-422b-1224: FLLIPER_FORMHP_PFPOOL_DRAFT_TAIL=0 (formhp_pfpool.tail_scope, the MTP head behind every piece of a prompt's last 32 768 tokens): it cuts segments of its own in the general pool again
#: main-1224: FLLIPER_FORMHP_SOFT_LINE_REST=0 (formhp_chunk_fit._over_hard, every width decision): a wide pass keeps 400 MiB and what the book holds, and no width wider than the widest measured one is asked
#: main-1224: FLLIPER_FORMHP_STAGE_WHEN_USED=0 (formhp_swap_cascade.stage_unused, every booking): room is kept for the exchange's packets although none has lain on the host card, as before
#: nemochonk-1224: FLLIPER_FORMHP_SEND_WINDOW=0 (formhp_send_window, every prefill round): the requests to the partners leave one by one out of Python, as before
#: v100-1224: FLLIPER_FORMHP_FLAG_WORD=0 (formhp_transport.flag_word_on, a partner card, every sub-chunk): "your rows are read" is copied behind the answer that is leaving again, not written by the stream
#: v100-1225: FLLIPER_FORMHP_PASS_TALLY=<n> (formhp_pass_tally.window, every prompt pass, on every card): every pass whose round number n divides counts who computed which expert of which row, and says
#: ERROR where a lookup was computed not once; 1 (default) = every one, 0 = none
#: v100-1225: FLLIPER_FORMHP_PASS_SKETCH=<rows> (formhp_pass_sketch.make, every prompt pass, on every card): passes of at least so many rows leave a file with a few numbers a row of every step, beside this
#: file (pass-sketch/); 0 = none; .._FILES: at most so many a process
#: v100-1226: FLLIPER_FORMHP_ROUTE_SWAP=<layer>:<row from the end>:<expert out>:<expert in> (formhp_route_edge.turn, every layer of a prompt's pass whose requests are all called probe-..): in that row the two
#: experts' router numbers change places in front of the top-k; =edge: the request's name says which choice (probe-edge-<layer>-<row from the end>-..); empty = nothing
#: qwen-1225, the ways an expert in host RAM is computed, each to be taken out of a running server by itself; all of them ask at the first layer of a pass or at a round's boundary, so a pass and a round go
#: one way from end to end, and the 5090 alone decides:
#: FLLIPER_FORMHP_STREAM_ALL_HOST_ONLY=1 (formhp_peer_cold, every wide pass): the 5090 computes every cold expert of the pass, the 3080s none
#: FLLIPER_FORMHP_PFHYB=0 (formhp_peer_cold, every wide pass): no expert is left out of the stream for the processor; FLLIPER_FORMHP_PFHYB_CPU_MAX_ROWS=<rows> only in passes up to that width;
#: FLLIPER_FORMHP_PFHYB_RESCUE=0 (every window): one that was left out and turned out to be wanted stays with the processor; FLLIPER_FORMHP_PFHYB_RESCUE_EARLY=0: it is fetched at the window's end
#: FLLIPER_FORMHP_COLD_MCP_MIB=0 (formhp_cold_stream, every second): no converted expert is kept for the next time
#: FLLIPER_FORMHP_ZC=0 (formhp_zc, every tick): no card reads a CPU row in place, the door computes them all; FLLIPER_FORMHP_ZC_PEERS=0 only the 3080s do not; FLLIPER_FORMHP_ZC_STAGE=0 only the 5090
#: does not take some of the door's rows
#: v100-1225: FLLIPER_FORMHP_ROUND_TALLY=<n> (formhp_round_tally.Watch, the host's thread): of the recorded rounds every n-th (default 1: all of them), every short piece of a prompt and every round a change of the tier
#: table becomes due at counts who computed which expert, as FLLIPER_FORMHP_PASS_TALLY has it for the wide passes; 0 = none. (.._NODES=0, read at the start and not by this file: no such kernel at all)
#: FLLIPER_FORMHP_FRESH_FILL=zero | odd (1) | big | nan, each with +wait (formhp_fresh_fill, every prompt pass, on every card): what a pass uses without a value is filled before anybody writes to it -- the same
#: prompt with two different values must come out the same; for a search, 0 = as it comes. FLLIPER_FORMHP_FRESH_FILL_WHAT=pass,whole,ring,page,inbox: only these parts (default all)
#: nemochonk-422b-1225: FLLIPER_FORMHP_PF_LEVEL=0 (layers/moe/formhp_pflevel.on, the first window of every short prompt pass): the CPU split and then PFBAL's split the experts in host RAM, as
#: before; FLLIPER_FORMHP_PF_LEVEL_CPU_ASIDE=0: the CPU's part of it on the host thread again; FLLIPER_FORMHP_PF_LEVEL_WAVE=<experts>: how many the 5090 loads at a time there (0 = 128 MiB of them); FLLIPER_FORMHP_PF_LEVEL_COPY_AHEAD=1: copies ahead
#: in such a pass again; FLLIPER_FORMHP_PF_SHORT_ROOM=0 (formhp_short_room.on, every question): lent expert rows make room for the plan line's gigabyte beside a pass of fewer than 1 024 rows again
#: nemochonk-422b-1225: FLLIPER_FORMHP_HEAT_FEED_EVERY=<rounds> (formhp_graph_window.heat_feed_every, every launched round): how often the placement gets the decode's lookups; 0 = as before
#: and FLLIPER_FORMHP_CHUNK_WHOLE_REST=0 (formhp_chunk_fit.whole_rest, every width decision): a prompt's rest is cut in two at the plan line again
#: nemochonk-422b-1225: FLLIPER_FORMHP_MTP_KEEP=<n> and FLLIPER_FORMHP_MTP_KEEP_MODE=drop | reroute (formhp_mtp_probe.keep, behind every prompt pass, with FLLIPER_FORMHP_MTP_PROBE=1 at the start)
#: formhp-pd-1227: FLLIPER_FORMHP_PD (models/deepseek_v41_pd.level, every pass of a long prompt): 0 = its middle goes with the partner cards, 1 (the model's default) = in wide pieces on the 5090 where the measured times say so, 2 = always;
#: FLLIPER_FORMHP_PD_ROWS (tokens of a piece at the most, every piece), FLLIPER_FORMHP_PD_RING (experts on their way at once, every prompt pass), FLLIPER_FORMHP_PD_RANGE (rows a block's dense part takes at once),
#: FLLIPER_FORMHP_PD_END=0 (every prompt): the pieces end in front of the prompt's last tokens, which go through all blocks with the partner cards again; FLLIPER_FORMHP_PD_HELP=1 (every
#: piece): the 3080s compute the experts they hold for the 5090's wide pieces, 0 (the default) = it brings them over; FLLIPER_FORMHP_PD_LANES=1..4 (every prompt pass): streams
#: the waves of experts are copied on in turn; FLLIPER_FORMHP_PD_FEW_ROWS (formhp_pd_exl3, every expert): one with fewer rows is computed packed, 0 (the default) = everybody is unpacked
#: FLLIPER_FORMHP_PD_LINE (formhp_pd_tools.level, every long prompt; at the boot > 0, or no partner card has a stage): 0 = no prompt goes through all cards as a pipeline, 1 = those that are surely faster
#: that way by the server's reckoning, 2 = those of two pieces and more; FLLIPER_FORMHP_PD_CUT ("0:3 3:1 ..", rank:blocks, every prompt): who computes which blocks; FLLIPER_FORMHP_PD_PLACES (every prompt): places for a piece on
#: a partner card, 1 or 2; FLLIPER_FORMHP_PD_LINE_ROWS (every prompt): tokens of a piece at the most; FLLIPER_FORMHP_PD_LINE_RING (every prompt): experts
#: of a partner card's ring; FLLIPER_FORMHP_PD_PLACE (formhp_pd_place, every prompt): pieces from which on a partner card holds the experts of its own blocks that lie in RAM (3), 0 = they come every piece
#: FLLIPER_FORMHP_PD_STAY (formhp_pd_tools, every prompt): 1 = the experts of a card's blocks stay with it for the prompt, 0 = they come with every piece (not set: GGUF experts stay);
#: FLLIPER_FORMHP_PD_GUESTS=0 (formhp_pd_room, every prompt): the 5090 and the exchange's ring take no experts that make room; FLLIPER_FORMHP_PD_SHELF=0 (every prompt): nor does RAM that nobody uses, they are read back;
#: FLLIPER_FORMHP_PD_SHELF_LEAVES_GIB (every prompt): GiB of that RAM that stay free (0)
#: 422b-1227: FLLIPER_FORMHP_COPY_GATE_ANSWERS=0 (formhp_peer_cold._in_pieces, every layer's experts on a 3080): they come in one go there again, its answers stand behind them
#: ds41-1228: FLLIPER_FORMHP_PF_LEVEL_BESIDE=0 (formhp_pflevel, a routed pass's first window): the prices of the pass before as they are, whatever its size and whatever the 3080s loaded beside the 5090
#: ds41-1228: FLLIPER_FORMHP_PFHYB_RANGES=0 (formhp_pfhyb.LightByRange, every window of a wide pass in ranges): the CPU's part of a window is one job again, the first range waits for all of it
#: 422b-1227: FLLIPER_EXL3_DENSE_INT8=1 (layers/quantization/exl3.dense_int8_on, every dense EXL3 product of a prompt's pass on the 5090): the activations in 8 bits on the INT8 tensor cores
#: FLLIPER_ML5_TOPK_SAMPLE_FROM=0 (kernels/ops/elementwise/topk_flashinfer.sample_from, every selection of a prompt's step): the radix kernel picks at every width again; <keys> = from there on by a sample
#: 422b-1227: FLLIPER_EXL3_MOE_TOGETHER=0 (expfmt/kernel_impl/exl3_recon.on, every wide call whose row counts the host knows): the grouped kernel serves it as every other one
#: FLLIPER_FORMHP_GGUF_TILES=0 (expfmt/kernel_impl/gguf_tiles.on, every call of a prompt's IQ1_S / IQ2_XXS experts on a 5090 and a 3080): llama.cpp's MMQ with 8-bit activations serves it again
#: (a recorded round keeps the kernels it was recorded with: which, only the start decides)
#: 422b-1227: FLLIPER_EXL3_MOE_TILES=0 (expfmt/kernel_impl/exl3_cuda.row_tiles, every wide call of EXL3 experts): one launch with 16 rows a tile again
#: FLLIPER_FORMHP_PFBAL_COPY_HIDES=0 (formhp_pfbal.terms, every window of a wide pass): a partner on a slow link is priced with the whole copy of an expert, not with what is left of it beside its work
#: ds41-1227: FLLIPER_FORMHP_TIER_CALL_ROWS=<rows> (formhp_tier_calls, every window): what the 5090 gives its expert kernel in one call (8192), 0 = a call a sub-chunk again
#: FLLIPER_FORMHP_GGUF_TILES_ADD=0 (formhp_cold_stream.GpuStreamColdWave.pass_begins, once a prompt pass, at its begin): the 5090's streamed GGUF experts have sums of a call's own again and are added by torch, as before. Has to
#: leave this list, for the start alone, from the day experts are planned into the 160 MiB those sums need (gguf_tiles.ENV_ADD)
#: nemochonk-422b-1225: FLLIPER_FORMHP_COPY_GATE=0 | event | word (formhp_copy_gate.setting, every wave of a wide pass, the 5090 and a card whose requests come over its own link): the experts come a wave
#: at a time again | in pieces over two streams in turn | in pieces with a word, both without a probe; another text = the 5090's probe again (a partner card: in turn). FLLIPER_FORMHP_COPY_GATE_MS=<ms>: a piece's time on the link (0.7)
#: nemochonk-422b-1225 (formhp_ram_rule, every scan of the exchange with the host's RAM): FLLIPER_FORMHP_XCHG_V100=0 = the V100s keep the experts they hold;
#: FLLIPER_FORMHP_RAM_RULE=looks = Basalt's counters rank, as before (default mix), FLLIPER_FORMHP_RAM_RULE_MARGIN=<share of rounds> (default 0.034; 0.022 = more exchanges)
#: and FLLIPER_FORMHP_RAM_COPY_THREAD=0 (formhp_ram_refill, every copy): the scheduler thread issues the 5090's copies from and to the RAM itself, as before
#: FLLIPER_FORMHP_RAM_ONE_JOB=0 (formhp_ram_refill.OneJob, every copy between the 5090 and the RAM): a task of the copy thread's for each; 1, the default: one job of the swap engine's a scan and way
#: ds41-1229: FLLIPER_FORMHP_PROMPTS_BESIDE=0 (formhp_graph_window.prompts_beside_on): the exchange in front of a prompt takes as many steps as it finds something to do, and a recorded round that reads a prompt is a pass
#: for it; 1, the default: it goes on beside such rounds as beside an answer's, and in front of a prompt it ends with the switch that is open
#: FLLIPER_FORMHP_XCHG_ONE_CALL=0 (formhp_xchg_plan, every scan of the exchange): its steps decide one by one; 1, the default: one C call decides all of them
#: FLLIPER_FORMHP_RAM_FAR=0 (formhp_ram_far, every copy between the 5090 and RAM its process did not register): the driver stages the row inside the copy call, the round in front of it first; 1, the default: the row goes through a page-locked place, on a thread
#: FLLIPER_FORMHP_PEER_RAM_LANE=1 (formhp_peer_ram, every copy between a partner card and RAM its process did not register): through the engine's ring, the card's rounds do not wait; 0, the default: through the driver's own buffer inside the call
#: FLLIPER_FORMHP_V100_LANE_GIVES_WAY=0 (formhp_bufswap_peer.at_boundary, a round of a V100 with GGUF or EXL3 experts whose lane is at its loads): the round waits until the lane has ordered all it has, also where no record
#: is to be taken over
#: nemochonk-422b-1225: FLLIPER_FORMHP_RAM_SHARE=0|1 (formhp_ram_share, every tick of the scheduler): the partner cards take experts in host RAM off the processor in a decode round; a start that began with 0 stays at 0
#: FLLIPER_FORMHP_RAM_SHARE_LOOK=0 (formhp_ram_share, every tick of the scheduler): its table decides alone, whatever comes of it; 1, the default: some are given away only where that ended the layers earlier
#: v100-1225: FLLIPER_ML5_GDP_PROMPT_SCAN=0 (mistral_large_5.gdp_prompt_scan_on, every prompt pass): the recurrence of the linear attention through the expansion and fla's kernels again
#: v100-1225: FLLIPER_FORMHP_PASS_PRICE=0 (formhp_pass_price.on, every width decision): a wide pass of a prompt is priced by the last passes and the pool's own lines again, not by one line through all the
#: passes of the run that streamed every cold expert into a pool of their own
#: v100-1225: FLLIPER_ML5_PASS_LOWPEAK=0 (models/mistral_large_5.pass_lowpeak_on, every prompt pass): what a block has read stays on the card until the block returns, and the embedded rows until the pass does
#: v100-1225: FLLIPER_FORMHP_STAGED_KEEP=0 (formhp_transport.staged_keep_on, every put into the host window): the payload is marked as used by the copy stream as well
#: v100-1225: FLLIPER_FORMHP_COLD_STREAM_RING=<slots>, FLLIPER_FORMHP_COLD_STREAM_RING_DEEP=<slots> (formhp_cold_stream.ring_slots_now, every layer of a pass that streams): the experts that may be on their way or wait on
#: the card, in whole waves of 32; the second for windows from 16 384 rows on
#: v100-1225: FLLIPER_FORMHP_COLD_STREAM_INFLIGHT=<experts> (formhp_cold_stream.inflight_now, whenever copies are queued ahead): so many of them at most while partner cards' sums still have to come in; 0 = as the ring takes
#: v100-1225: FLLIPER_FORMHP_COLD_VIEWS=0 (formhp_cold_stream.cold_views_on, every layer of a pass that streams): EXL3 experts are copied out of the ring before they are computed
#: nemochonk-1224: FLLIPER_FORMHP_RATIO_METER=<rounds>[:<name>] (speculative/formhp_ratio_meter, behind every decode round of the MTP worker): how often a drawn draft would be accepted; 0 = off
#: v100-1225: FLLIPER_FORMHP_ANSWER_GUARD=0 (formhp_answer_guard, every 64th result): nobody looks any more whether an answer lacks an expert or holds numbers that are none
#: v100-1225: FLLIPER_FORMHP_CLASS_COST_STARTS=0 (formhp_tier_cost.starts_on, every fit of the partner cards' costs): what a lookup costs on a card is this start's own fit alone again, whatever its error
#: v100-1225: FLLIPER_FORMHP_SEEN_THERE=0 (formhp_graphclock.seen_there_on, every sampled round): whether the 5090 waited for a partner is told by 2 us on the clock again, not by the kernel's own word
#: v100-1225: FLLIPER_QSA_TOPK_SAMPLE_FROM=<scores> (kernels/ops/elementwise/fast_topk.sample_from, every selection of the sparse attention, but what is recorded): from this many blocks on a row takes
#: its candidates by a sample and one scan (default 12288, where it pays); 0 = two scans and the look behind an overflowing bin at every length
#: v100-1225: FLLIPER_ML5_GDP_PIECE_ROWS=0 (models/mistral_large_5.gdp_piece_rows, every prompt pass): the prompt kernels of the linear attention take all rows of a pass at once
#: nemochonk-422b-1225: FLLIPER_FORMHP_PEER_RING_AIR_MIB=<MiB> (formhp_peer_vram.ring_air_mib, every prefill round's end): what a partner card's ring of streamed experts leaves free above near-OOM + reserve
#: nemochonk-422b-1225: FLLIPER_FORMHP_PARTNER_LEND_FILL=0 | _FROM_ROWS=<n> | _RING=peer:<n>,v100:<n> (formhp_partner_lend, formhp_lent_stage; every tick, every prompt, every prefill round's end): the partner
#: cards' lent rows stay empty in a decode | a prompt of more rows takes them back (a large number: never, it runs with the small ring) | a smaller ring of the rows the boot has lent
#: v100-1225: FLLIPER_FORMHP_PFHYB_CPU_MAX_ROWS=0 (formhp_pfhyb.cpu_max_rows, a round's first window): from so many rows on a wide pass streams every cold expert and leaves the CPU nothing; 0 = never
#: qwen-1226: FLLIPER_FORMHP_PASS_END=0 (formhp_pass_end, every window of a prompt pass): the books of a pass (ring slots, counts, headers) are done behind its last answer again, while no card has anything to do
#: v100-1226: FLLIPER_FORMHP_WRONG_SUM=0 (formhp_wrong_sum, every finding of FORMHP-PASS-TALLY and FORMHP-ROUND-TALLY): a wrong sum is said and the answer goes on
#: FLLIPER_FORMHP_TEXT_REPEAT=0 (speculative/formhp_text_repeat.on, every round): a round has the drafter's proposals alone, none out of the conversation's own text
#: FLLIPER_FORMHP_TEXT_ALIKE=0 (speculative/formhp_text_repeat.Repeats.sure, every round): the tokens of a copy out of the text are all as sure as its length says, whatever the other places with the same end say, as before
#: FLLIPER_FORMHP_XCHG_ROUND_END=0 (formhp_bufswap_exec.round_end_on, every round): the exchange beside a round goes on when the round is over and the card waits for it, as before
#: FLLIPER_FORMHP_PD_HALVES=0 (models/deepseek_v41_pd.halves_on, every wide piece on the home card alone): the streams of a piece stand in fp32 and go through several passes, as before
#: FLLIPER_FORMHP_ROWS_FIRST=0 (formhp_bufswap_exec.rows_first_on, every scan): a layer's experts in host RAM are listed and sorted before a partner card's free row is looked for, as before
#: FLLIPER_DS41_ROUTER_BIAS=fp16 (models/deepseek_v41_router.Turned, in front of every prompt; a card that computes a stage of one reads it with its weights): the routers' bias rounded, as the EXL3 export has it
#: FLLIPER_FORMHP_RECORD_FIRST=1 (formhp_swap_cascade._record_first, every boundary): the record of the last switch goes out in front of the executor's turn, a switch every boundary; 0, the default: every other one
#: DeepSeek-V4.1: FLLIPER_FORMHP_LATE_RECORD=0 (formhp_swap_cascade.late_switch, every round): the switch a round's late look opens is sent behind the next launch, as before: a switch every other round
#: DeepSeek-V4.1: FLLIPER_FORMHP_STAGED_FLAG_CALLBACK=0, FLLIPER_FORMHP_STAGED_ROWS_DIRECT=0 (formhp_transport, every answer and every request of a prompt on a V100): its thread waits for the card behind every
#: answer, as before; the rows of a request go through the thread to the card, as before
#: FLLIPER_FORMHP_PFHYB_UPLINK_GBPS=<GB/s> (formhp_pfhyb.uplink_now, every wide pass; 26): what the link brings all cards together; the less, the more experts of few rows a wide pass leaves to the processor.
#: A short pass that loads by the routes keeps the rate the server started with (formhp_construct: cpu_split.uplink)
#: DeepSeek-V4.1: FLLIPER_FORMHP_PFHYB_FIRST=0 (formhp_peer_cold._first_rows, every wide pass): what the first piece of a prompt leaves to the processor goes by the heat of earlier texts, as before
#: DeepSeek-V4.1: FLLIPER_DS41_KV_LEAVES=0 (models/deepseek_v41_keep.leaves_on, every turn of the scheduler behind an answer): the conversation keeps its place on the card until somebody else comes, as before
#: DeepSeek-V4.1: FLLIPER_DS41_SEARCH=0 (models/deepseek_v41_index.on, every prompt piece at every block that picks): the compressed rows are searched as before; a recorded round keeps the search it was
#: recorded with
#: DeepSeek-V4.1: FLLIPER_DS41_TOPK=0 (models/deepseek_v41_index.topk_on, every pick of a prompt piece): the best rows by torch's topk, as before
#: DeepSeek-V4.1: FLLIPER_DS41_SEARCH_FP4=0 (models/deepseek_v41_index_fp4.on, every prompt piece at every block that looks at all rows): the scores through the Triton launch in fp16, as before
#: DeepSeek-V4.1: FLLIPER_DS41_PROMPT_KERNEL=0 (models/deepseek_v41_prompt_attn.adds_up_in, every 1 024 tokens of a prompt at every block): a prompt's attention through the Triton launch, as before; 16 = Basalt's
#: kernel with sums in fp16 instead of fp32
#: DeepSeek-V4.1: FLLIPER_DS41_STREAMS=0 (models/deepseek_v41_streams.on, twice a block and range of a piece that runs through all cards): the hyper-connections of a pipeline's blocks through a copy of the streams
#: in fp32, as before. (A partner card's room has been booked by the time a prompt runs: turn it between two of them)
#: DeepSeek-V4.1: FLLIPER_DS41_ENGRAM_ROWS=0 (models/deepseek_v41_engram_rows.on, every round): its Engram rows are read one by one from Python, those of its drafts behind the launch, as before
#: DeepSeek-V4.1: FLLIPER_DS41_ROWS_OVER=0 (models/deepseek_v41_over.on, every piece of a prompt at its beginning and at both Engram blocks): its table rows go to the card by Tensor.to, the host stands meanwhile, as before
#: DeepSeek-V4.1: FLLIPER_DS41_SHORT_PIECES=0 (models/deepseek_v41.V41Text.briefly, every sublayer of a short piece): its norms, the router's choice and the gated unit as torch wrote them; a start that was given 0 has timed
#: nothing and has them so for good. FLLIPER_FORMHP_PASS_BEHIND=0 (formhp_worker_forward.pass_behind_on, every pass of one chunk): it is reckoned in front of its answer's first token, as before
#: DeepSeek-V4.1: FLLIPER_DS41_DRAFT_SHORT=0 / 1 (models/deepseek_v41_dspark.short_list, every round, in a start that was given "both"; else the start decides): the drafter picks out of the whole vocabulary / a short list
#: DeepSeek-V4.1: FLLIPER_DS41_DRAW=0 (models/deepseek_v41_markov.drawing, when a request begins; a start that was given 1): the drafts of a request with a temperature are the likeliest tokens, not drawn from the drafter's distribution
#: DeepSeek-V4.1: FLLIPER_DS41_TAKE=0 (models/deepseek_v41_take.on, every round with a temperature; a start that was given 1): the server's sampler draws the rounds' tokens; requests that begin have no drafts drawn
#: DeepSeek-V4.1: FLLIPER_DS41_DRAFT_AT_ONCE=0 (models/deepseek_v41_dspark.at_once, every round; a start that was given 1): the drafter takes two launches for three and four conversations again
#: DeepSeek-V4.1: FLLIPER_DS41_ROUND_ROWS_NOW=16 (models/deepseek_v41_server.rows_now, every round of several conversations): no more tokens a round than this; empty = up to the widest that is recorded
#: DeepSeek-V4.1: FLLIPER_DS41_DRAFT_METER=0 / 1 (models/deepseek_v41_meter, every round with a temperature; a measurement, for a start that was given 1 or ready): it does not look, and a round costs what it costs in any other start / how often a draft stands, the likeliest token
#: and a drawn one
#: DeepSeek-V4.1: FLLIPER_FORMHP_LAUNCH_FIRST=0 (models/deepseek_v41_ahead.first_on, every round): a round that is over when the host is through with its own work is followed by the next one behind the scheduler's work, as before
#: DeepSeek-V4.1: FLLIPER_DS41_WORDS_BEHIND=0 (models/deepseek_v41_words.on, every round): a round's words and rows are laid in front of its launch, as before
#: DeepSeek-V4.1: FLLIPER_DS41_ONCE_MORE=0 (models/deepseek_v41_ahead.again_on, every round): the host's steps between the drafter's word and the next launch are not gone through once while the drafter runs
#: DeepSeek-V4.1: FLLIPER_DS41_BLOCK_TRACE=<folder> (models/deepseek_v41_trace, every piece of a prompt of at most 4 096 tokens; a measurement): what every block was given, which experts it chose and what they gave back;
#: with FLLIPER_DS41_BLOCK_TRACE_HELD=<key> requests whose extra_key begins with the key, and no others, are read again with the first reading's rows given to every block (their answers are of no use)
#: DeepSeek-V4.1: FLLIPER_DS41_FAST_PRODUCTS=0 (models/deepseek_v41_server.fast_products, every 1 024 tokens of a prompt at every block): the queries' and the output groups' products of a prompt's attention
#: through torch, as before
#: DeepSeek-V4.1: FLLIPER_EXL3_DENSE_UNPACK_ROWS=<n> (layers/quantization/exl3.unpack_min_rows, every dense product of packed weights): from n rows on through the unpacked weight, 0 = never; without a figure as the
#: prompts of the model have shown it (EXL3-UNPACK-ROWS), 512 until then. Not at or below 32: a recorded round would keep the way it was recorded with
#: DeepSeek-V4.1: FLLIPER_FORMHP_PAGED_TO_CPU=0 (formhp_peer_cold.far_to_cpu_on, every window of a prompt): an expert in host RAM that no process registered is loaded by the card the split gave it, its thread
#: stands in the copy call for 5 ms and for all the card had queued before it, as before; ``routed`` = the CPU computes those of a routed window alone
#: DeepSeek-V4.1: FLLIPER_FORMHP_LANDED=0 (formhp_landed, every wave of the 5090's): such an expert that it does load is staged by the driver inside the copy call, not brought through page-locked memory
#: FLLIPER_FORMHP_HEAT_ORDER=0 (formhp_heat_order.on, every scan of the exchange with the host's RAM): the V100s that no chain names exchange with the RAM alone, no pairs with a faster card
#: FLLIPER_FORMHP_HEAT_DIRECT=0 (formhp_heat_order.direct_on, every such scan): those pairs go over the RAM, two a scan; no card writes another one's rows, none goes by way of a V100's landing area
#: FLLIPER_FORMHP_V100_DIRECT=0 (formhp_card_station.open_now, every exchange): what goes by way of a V100's landing area goes over the host's RAM: every pair with a V100 for the Qwen, the 5090 and a V100 with EXL3
#: FLLIPER_FORMHP_CARD_PATHS=0 (formhp_card_paths.on, every exchange): .. and so does everything else between two partner cards; the 5090 and the 3080s stay as they are
#: cpu-input-1228: FLLIPER_FORMHP_CPU_BIG_PIECES=0 (formhp_cpu_tier.on_switches, from the processor's next run on): EXL3 experts in host RAM are cut into row blocks again, the input turned anew for each, and GGUF ones into pieces of 48 KiB;
#: FLLIPER_FORMHP_CPU_ALONG_INPUT=0 (the same place): so are those of a decode round, which are cut along their input otherwise
#: FLLIPER_FORMHP_PROMPT_FIRST=0 (formhp_bufswap_exec, every scan): the exchange looks for its next moves also while a prompt takes lent rows back
#: FLLIPER_FORMHP_LENT_HEAT=0 (formhp_lent_heat.on, every scan): who lives in the 5090's lent rows stays there until a prompt takes them back
#: FLLIPER_FORMHP_PROMO_RULE=share | looks | estimate (formhp_promo.rule_of, every scan): the 5090 and the 3080s change places by the rank of the exchange with the RAM, as every other card | by Basalt's counters
#: | by the estimate
#: ds41-1228: FLLIPER_FORMHP_LANDED_EARLY=0 (formhp_landed, every layer): .. its copy into page-locked memory begins with its own wave, not with the first one of its layer
#: ds41-1228: FLLIPER_FORMHP_ROUTED_RING=0 (formhp_routed_ring, every window of a routed pass): the 5090 makes the buffers for its experts of host RAM a call anew and begins to load behind its own experts, as before
#: ds41-1228: FLLIPER_FORMHP_HEAT_AHEAD=0 (formhp_heat_ahead, every window of a routed pass): behind a window the 5090 sends for nothing of the next one, as before; without the ring above there is nothing to send into
#: ds41-1229: FLLIPER_FORMHP_HEAT_AHEAD_TWICE=0 (formhp_heat_ahead.groups, at a pass's first window): one group of experts goes ahead in a pass of more than 1 024 rows, too; 1, the default: up to two
#: ds41-1229: FLLIPER_FORMHP_LOAD_TURNS=0 (formhp_copy_gate.Turns, at every expert, read by the partner cards; the 5090's clock says how many rounds began late with it: pw_l0_gt1ms): a partner card has all experts of a step
#: of the exchange in its copy engine's queue at once, the first copies of its next round behind them; 1, the default: one behind the other, what is small in between
#: ds41-1228: FLLIPER_FORMHP_LEND_ZERO_ONCE=0 (formhp_lend_vmm.zero_once_on, every level of lent rows the page thread backs): it waits for the card behind every piece with a new page, not once a level
#: ds41-1229: FLLIPER_FORMHP_VMM_BACK_RUNS=0 (mem_cache/kv_vmm_backing.back_runs_on, every give-back of lent rows): their pages go back to the driver one by one; 1, the default: a run of them in one step
#: DeepSeek-V4.1: FLLIPER_FORMHP_ROUNDS_AHEAD=0 (formhp_rounds_ahead, the first decode step of every request): the scheduler launches the next round when it has taken over every token of the last one, as before
#: FLLIPER_FORMHP_GGUF_FUSED=0 (expfmt/kernel_impl/gguf_fused_sm70.ready, every call of a prompt's IQ1_S / IQ2_XXS experts on a V100): the 1Cat library's products with 8-bit activations serve it again
NAMES = ("FLLIPER_FORMHP_GGUF_FUSED", "FLLIPER_FORMHP_GGUF_TILES", "FLLIPER_FORMHP_STAGED_FLAG_CALLBACK", "FLLIPER_FORMHP_STAGED_ROWS_DIRECT", "FLLIPER_FORMHP_WRONG_SUM", "FLLIPER_FORMHP_PASS_END", "FLLIPER_QSA_TOPK_SAMPLE_FROM", "FLLIPER_FORMHP_CLASS_COST_STARTS", "FLLIPER_FORMHP_SEEN_THERE", "FLLIPER_FORMHP_ANSWER_GUARD", "FLLIPER_FORMHP_ROUTE_SWAP", "FLLIPER_FORMHP_RATIO_METER", "FLLIPER_FORMHP_PASS_PRICE", "FLLIPER_FORMHP_COLD_VIEWS", "FLLIPER_FORMHP_STAGED_KEEP", "FLLIPER_ML5_PASS_LOWPEAK", "FLLIPER_FORMHP_ROUND_TALLY", "FLLIPER_FORMHP_PASS_SKETCH", "FLLIPER_FORMHP_PASS_SKETCH_FILES", "FLLIPER_FORMHP_PASS_TALLY", "FLLIPER_FORMHP_STREAM_ALL_HOST_ONLY", "FLLIPER_FORMHP_PFHYB", "FLLIPER_FORMHP_PFHYB_CPU_MAX_ROWS", "FLLIPER_FORMHP_PFHYB_RESCUE", "FLLIPER_FORMHP_PFHYB_RESCUE_EARLY", "FLLIPER_FORMHP_PFHYB_UPLINK_GBPS",
         "FLLIPER_FORMHP_COLD_MCP_MIB", "FLLIPER_FORMHP_ZC", "FLLIPER_FORMHP_ZC_PEERS", "FLLIPER_FORMHP_ZC_STAGE", "FLLIPER_FORMHP_SEND_WINDOW", "FLLIPER_FORMHP_STAGE_WHEN_USED", "FLLIPER_FORMHP_PREPARE_NOSYNC", "FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS", "FLLIPER_FORMHP_PF_OVERLAP", "FLLIPER_FORMHP_PLACER_LINE_S", "FLLIPER_FORMHP_BUFSWAP_XCHG_HOLD", "FLLIPER_FORMHP_KVS_ARENA",
#: qwen-1224: FLLIPER_FORMHP_PF_OVERLAP_SHORT_A=1 (formhp_pf_overlap.a_chunks, every cut in two): the front range of a pass is never the longer one; 0, the default = cut at the sub-chunk nearest its middle
         "FLLIPER_FORMHP_HEAT_RING", "FLLIPER_FORMHP_PROMO_PROMPT_SEED", "FLLIPER_FORMHP_PROMO_RULE", "FLLIPER_FORMHP_PROMO_EVEN", "FLLIPER_FORMHP_SWAP_VICTIM_PREFILL_W",
         "FLLIPER_FORMHP_GRAMMAR_OVERLAP", "FLLIPER_FORMHP_CXXLOOP_GRAMMAR", "FLLIPER_FORMHP_FLIP_RECORD_STREAM", "FLLIPER_FORMHP_BUFSWAP_BATCH", "FLLIPER_FORMHP_BUFSWAP_ROUND_MS",
         "FLLIPER_FORMHP_BUFSWAP_RUN_MS", "FLLIPER_FORMHP_PROMO_PRICE_MS", "FLLIPER_FORMHP_EDIT_READERS",
         "FLLIPER_FORMHP_L2PF_MIB", "FLLIPER_FORMHP_L2PF_MID_MIB", "FLLIPER_FORMHP_L2PF_LEAD_US",
         "FLLIPER_FORMHP_GDN_ASIDE", "FLLIPER_FORMHP_PF_OVERLAP_LOGPROB",
         "FLLIPER_FORMHP_MTP_PREFILL_KV", "FLLIPER_FORMHP_MTP_CAP", "FLLIPER_FORMHP_MTP_RULE", "FLLIPER_FORMHP_MTP_CALIB",
         "FLLIPER_FORMHP_PEER_ONE_START", "FLLIPER_FORMHP_PEER_PLAIN_ROUND", "FLLIPER_FORMHP_ACK_BELL_SPLIT", "FLLIPER_FORMHP_STATE_ONLY_READ", "FLLIPER_FORMHP_NO_ANSWER_S",
         "FLLIPER_FORMHP_DOOR_EARLY", "FLLIPER_FORMHP_TAIL_QUICK", "FLLIPER_FORMHP_DRAFT_VOCAB", "FLLIPER_FORMHP_GC_QUIET", "FLLIPER_FORMHP_ARRIVED", "FLLIPER_FORMHP_FILL_KEEP",
#: v100-1224: FLLIPER_FORMHP_V100_RUN_ROWS=64 | 32 (formhp_v100_experts_exl3.run_rows, a V100, every window of a prompt): an EXL3 expert's weights are decoded once for up to that many rows; 8 = anew for
#: every eight, as before
         "FLLIPER_ML5_W8A16_PREFILL_KERNEL", "FLLIPER_ML5_W8A16_PREFILL_FOLD", "FLLIPER_ML5_W8A16_PREFILL_BF16", "FLLIPER_ML5_PREFILL_SHADOW",
         "FLLIPER_FORMHP_GGUF_TILES_ADD",
         "FLLIPER_ML5_LOGIT_TAP", "FLLIPER_FORMHP_PASS_PROFILE", "FLLIPER_FORMHP_PF_OVERLAP_TURN", "FLLIPER_ML5_GDP_CUT_ONCE", "FLLIPER_FORMHP_PF_RAM_ASK",
         "FLLIPER_FORMHP_SHORT_READ", "FLLIPER_FORMHP_SHORT_READ_CHECK", "FLLIPER_FORMHP_SHORT_READ_CHECK_LIMIT", "FLLIPER_FORMHP_SHORT_READ_WAY",
         "FLLIPER_FORMHP_PF_SMALL_EVERY", "FLLIPER_FORMHP_ALLOC_STAMP", "FLLIPER_FORMHP_KVS_SHORT_TURN", "FLLIPER_FORMHP_FAST_INTAKE",
         "FLLIPER_FORMHP_PROBES_DROP", "FLLIPER_FORMHP_SEAT_ROWS", "FLLIPER_FORMHP_PF_RELIEF", "FLLIPER_FORMHP_PF_RELIEF_OVERLAP",
         "FLLIPER_FORMHP_PF_RELIEF_SIT_OUT", "FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS", "FLLIPER_FORMHP_HC_PROMPT",
         "FLLIPER_FORMHP_PF_RELIEF_CPU", "FLLIPER_FORMHP_PF_RELIEF_WANT_COLD", "FLLIPER_FORMHP_PF_RELIEF_TWO", "FLLIPER_FORMHP_GDN_PROMPT", "FLLIPER_FORMHP_QSA_PROMPT",
         "FLLIPER_FORMHP_ROOM_VA", "FLLIPER_FORMHP_ROOM_VA_NEED", "FLLIPER_FORMHP_ROOM_VA_CHECK", "FLLIPER_FORMHP_SEAT_ROWS_FETCH",
         "FLLIPER_FORMHP_MOVE_FIRST", "FLLIPER_FORMHP_KVS_ROLL", "FLLIPER_FORMHP_KVS_ROLL_AHEAD", "FLLIPER_FORMHP_KVS_AHEAD_GATHER", "FLLIPER_FORMHP_PFEXPERTS", "FLLIPER_FORMHP_PFEXPERTS_MIN_ROWS", "FLLIPER_FORMHP_COLD_BESIDE", "FLLIPER_FORMHP_COLD_PLAN_FIRST", "FLLIPER_FORMHP_ROPE_ROWS_PROMPT",
         "FLLIPER_FORMHP_SEATPUT", "FLLIPER_FORMHP_PFSEND_ASIDE", "FLLIPER_FORMHP_SHORT_PASS", "FLLIPER_FORMHP_SHORT_PASS_FRAC", "FLLIPER_FORMHP_SEATS_PASS_WAIT_MS",
         "FLLIPER_FORMHP_COLLECT_WINDOW", "FLLIPER_FORMHP_PF_OVERLAP_A_CHUNKS", "FLLIPER_FORMHP_DRAFT_TAIL", "FLLIPER_FORMHP_HC_DOWN", "FLLIPER_FORMHP_DENSE_H",
         "FLLIPER_FORMHP_PFLINE", "FLLIPER_FORMHP_CHUNK_NEED", "FLLIPER_FORMHP_PF_OVERLAP_RANGES", "FLLIPER_FORMHP_CHUNK_SHORT", "FLLIPER_FORMHP_PF_RELIEF_SIT_OUT_PART", "FLLIPER_FORMHP_AHEAD_COPY", "FLLIPER_FORMHP_SMALL_PASS_ROOM", "FLLIPER_FORMHP_SOFT_LINE", "FLLIPER_FORMHP_PEER_SHORT_HALF", "FLLIPER_FORMHP_PEER_ROOM_HARD_LINE", "FLLIPER_FORMHP_PFLINE_DUMP",
         "FLLIPER_ML5_WINDOW_FORK_ARM", "FLLIPER_ML5_TOPK_SHADOW", "FLLIPER_FORMHP_OUTPUT_FIRST", "FLLIPER_FORMHP_FIRST_TOKEN_AT_ONCE", "FLLIPER_FORMHP_TWINS",
         "FLLIPER_FORMHP_PF_OVERLAP_TRACK_LISTS", "FLLIPER_FORMHP_PFPOOL_OUTTRACE_EVERY",
         "FLLIPER_FORMHP_LAYERPF_ANY_GAIN", "FLLIPER_FORMHP_PF_OVERLAP_SHORT_A", "FLLIPER_FORMHP_SEAT_NEXT_PASS", "FLLIPER_FORMHP_PROBE_HEAT", "FLLIPER_FORMHP_BRANCH_SMALL_PAGE",
         "FLLIPER_FORMHP_LAND_BOOK_ASK", "FLLIPER_FORMHP_COLLECT_LEAD", "FLLIPER_FORMHP_KV_VMM_LATE_RETURN", "FLLIPER_FORMHP_LEND_ROWS_REST", "FLLIPER_FORMHP_LEND_PAUSE", "FLLIPER_FORMHP_VMM_BACK_RUNS", "FLLIPER_FORMHP_LEND_HEIGHT_STAND_S",
         "FLLIPER_FORMHP_V100_ROWS_AT_ONCE", "FLLIPER_FORMHP_V100_BYTES_S",
         "FLLIPER_FORMHP_PLE_INTAKE",
         "FLLIPER_FORMHP_STATE_WRITE_SPREAD",
         "FLLIPER_FORMHP_V100_FRESH_ASK",
         "FLLIPER_FORMHP_ANCHOR_KNOWN",
         "FLLIPER_FORMHP_NEXT_QUESTION", "FLLIPER_FORMHP_SMALL_PASS_ROWS", "FLLIPER_FORMHP_SHORT_REST",
         "FLLIPER_FORMHP_SAME_AGAIN", "FLLIPER_FORMHP_PFGAP_WHERE",
         "FLLIPER_HICACHE_L3_CHECK_THREADS", "FLLIPER_HICACHE_L3_READ_DIRECT", "FLLIPER_HICACHE_L3_READ_THREADS", "FLLIPER_HICACHE_L3_PAGE_SUM",
         "FLLIPER_FORMHP_PF_RELIEF_MIN_CHUNKS", "FLLIPER_ML5_EXPERTS_PREFILL_KERNEL", "FLLIPER_FORMHP_PF_RELIEF_SHARE", "FLLIPER_FORMHP_KV_FEW_PIECES",
         "FLLIPER_FORMHP_TOOK_PRICE", "FLLIPER_FORMHP_PRICE_LEAST", "FLLIPER_FORMHP_CHUNK_SERIES_WIDTH", "FLLIPER_FORMHP_PFPOOL_DRAFT_TAIL", "FLLIPER_FORMHP_SOFT_LINE_REST",
         "FLLIPER_FORMHP_L3_OWN_RIDS", "FLLIPER_FORMHP_PIN_LOCK", "FLLIPER_FORMHP_ROUTER_F32", "FLLIPER_FORMHP_PF_RELIEF_TELL",
         "FLLIPER_FORMHP_MATCH_AGAIN",
         "FLLIPER_FORMHP_PENALTY", "FLLIPER_FORMHP_PENALTY_DRAFT",
         "FLLIPER_FORMHP_TWIN_ROOM",
         "FLLIPER_PDFLIP_D_TWIN_RESULT_FIRST", "FLLIPER_PDFLIP_D_TWIN_PASS",
         "FLLIPER_FORMHP_FRONT_QUICK", "FLLIPER_FORMHP_GDN_PROMPT_ONE_ROWS", "FLLIPER_FORMHP_PFGRAPH_GDN_PROMPT", "FLLIPER_FORMHP_PFGRAPH_REPLAY", "FLLIPER_FORMHP_SCHED_CORE_LEAVE", "FLLIPER_FORMHP_PF_RELIEF_PRICE", "FLLIPER_FORMHP_PEER_COLD_PASS", "FLLIPER_FORMHP_PF_RELIEF_ALL_ROWS", "FLLIPER_FORMHP_PF_RELIEF_FROM_ROWS", "FLLIPER_FORMHP_CXXRUN_BOUNDS", "FLLIPER_PDFLIP_D_TWIN_RUNNING", "FLLIPER_FORMB_SYSTEM_STATE", "FLLIPER_FORMHP_LIVE_AUDIT_SLICE", "FLLIPER_FORMHP_LIVE_AUDIT_S", "FLLIPER_FORMHP_LIVE_AUDIT_N", "FLLIPER_FORMHP_FREE_SEGMENT", "FLLIPER_FORMHP_PF_RELIEF_SIT_OUT_COLD", "FLLIPER_FORMHP_PROMPT_ROWS", "FLLIPER_FORMHP_PROMPT_ROWS_COMPANY",
         "FLLIPER_FORMHP_V100_RUN_ROWS",
         "FLLIPER_FORMHP_FLAG_WORD",
         "FLLIPER_FORMHP_PEER_SILENT_S", "FLLIPER_FORMHP_PEER_QUIET_S", "FLLIPER_FORMHP_COPY_AGAIN", "FLLIPER_FORMHP_L3_ROOM", "FLLIPER_FORMHP_L3_PASS_FIRST", "FLLIPER_FORMHP_L2_ROOM", "FLLIPER_FORMHP_KVS_WIDE_WAY", "FLLIPER_FORMHP_FLAG_VIEW", "FLLIPER_FORMHP_PF_OWN",
         "FLLIPER_FORMHP_PF_RELIEF_SIT_OUT_COLD_N", "FLLIPER_FORMHP_PF_RELIEF_HALVES", "FLLIPER_FORMHP_SEATPUT_BLOCKS",
         "FLLIPER_FORMHP_PF_RELIEF_COLD_FROM", "FLLIPER_FORMHP_PF_RELIEF_AHEAD", "FLLIPER_FORMHP_PF_RELIEF_BY_SHARE",
         "FLLIPER_FORMHP_LIVE_AUDIT_SWEEP_MIN",
         "FLLIPER_FORMHP_XCHG_ROUND_REST",
         "FLLIPER_FORMHP_KV_RESERVE_RELEASE_SHARE", "FLLIPER_FORMHP_PF_RANGES_PROBE_EVERY", "FLLIPER_FORMHP_TABLE_ROUND",
         "FLLIPER_MAMBA_SLOT_ZERO_FILL",
         "FLLIPER_FORMHP_FRESH_FILL", "FLLIPER_FORMHP_FRESH_FILL_WHAT",
         "FLLIPER_FORMHP_MTP_KEEP", "FLLIPER_FORMHP_MTP_KEEP_MODE", "FLLIPER_FORMHP_HEAT_FEED_EVERY", "FLLIPER_FORMHP_CHUNK_WHOLE_REST",
         "FLLIPER_FORMHP_PF_LEVEL", "FLLIPER_FORMHP_PF_LEVEL_CPU_ASIDE", "FLLIPER_FORMHP_PF_LEVEL_WAVE", "FLLIPER_FORMHP_PF_LEVEL_COPY_AHEAD", "FLLIPER_FORMHP_PF_LEVEL_BESIDE", "FLLIPER_FORMHP_ROUTED_RING", "FLLIPER_FORMHP_HEAT_AHEAD", "FLLIPER_FORMHP_HEAT_AHEAD_TWICE", "FLLIPER_FORMHP_PF_SHORT_ROOM", "FLLIPER_FORMHP_COPY_GATE", "FLLIPER_FORMHP_COPY_GATE_MS", "FLLIPER_FORMHP_COPY_GATE_ANSWERS", "FLLIPER_FORMHP_LOAD_TURNS", "FLLIPER_EXL3_MOE_TILES", "FLLIPER_EXL3_DENSE_INT8", "FLLIPER_EXL3_MOE_TOGETHER", "FLLIPER_FORMHP_TIER_CALL_ROWS", "FLLIPER_ML5_TOPK_SAMPLE_FROM", "FLLIPER_FORMHP_PFBAL_COPY_HIDES", "FLLIPER_DS41_ROUTER_BIAS", "FLLIPER_FORMHP_XCHG_V100", "FLLIPER_FORMHP_RAM_RULE", "FLLIPER_FORMHP_RAM_RULE_MARGIN", "FLLIPER_FORMHP_RAM_COPY_THREAD", "FLLIPER_FORMHP_RAM_ONE_JOB", "FLLIPER_FORMHP_PROMPTS_BESIDE", "FLLIPER_FORMHP_XCHG_ONE_CALL", "FLLIPER_FORMHP_PEER_RAM_LANE", "FLLIPER_FORMHP_V100_LANE_GIVES_WAY", "FLLIPER_FORMHP_V100_COLD", "FLLIPER_FORMHP_RECORD_FIRST", "FLLIPER_FORMHP_ROWS_FIRST", "FLLIPER_FORMHP_XCHG_ROUND_END", "FLLIPER_FORMHP_TEXT_REPEAT", "FLLIPER_FORMHP_TEXT_ALIKE", "FLLIPER_FORMHP_RAM_FAR", "FLLIPER_ML5_GDP_PROMPT_SCAN",
         "FLLIPER_ML5_GDP_PIECE_ROWS", "FLLIPER_FORMHP_COLD_STREAM_RING", "FLLIPER_FORMHP_COLD_STREAM_RING_DEEP", "FLLIPER_FORMHP_COLD_STREAM_INFLIGHT", "FLLIPER_FORMHP_RAM_SHARE", "FLLIPER_FORMHP_RAM_SHARE_LOOK", 
         "FLLIPER_FORMHP_CARD_PATHS", "FLLIPER_FORMHP_V100_DIRECT", "FLLIPER_FORMHP_CPU_BIG_PIECES", "FLLIPER_FORMHP_CPU_ALONG_INPUT",
         "FLLIPER_FORMHP_PEER_RING_AIR_MIB", "FLLIPER_FORMHP_PARTNER_LEND_FILL", "FLLIPER_FORMHP_PARTNER_LEND_FROM_ROWS", "FLLIPER_FORMHP_PARTNER_LEND_RING",
         "FLLIPER_DS41_ENGRAM_ROWS", "FLLIPER_DS41_READ_ROUNDS", "FLLIPER_DS41_READ_ROWS", "FLLIPER_DS41_HOLD", "FLLIPER_DS41_RIDE", "FLLIPER_DS41_SHORT_PIECES", "FLLIPER_FORMHP_PASS_BEHIND", "FLLIPER_DS41_ROWS_OVER", "FLLIPER_FORMHP_LAUNCH_FIRST", "FLLIPER_DS41_ONCE_MORE", "FLLIPER_DS41_WORDS_BEHIND", "FLLIPER_DS41_DRAFT_METER", "FLLIPER_DS41_DRAW", "FLLIPER_DS41_TAKE", "FLLIPER_DS41_DRAFT_AT_ONCE", "FLLIPER_DS41_ROUND_ROWS_NOW", "FLLIPER_DS41_DRAFT_SHORT", "FLLIPER_DS41_BLOCK_TRACE", "FLLIPER_DS41_BLOCK_TRACE_HELD", "FLLIPER_FORMHP_ROUNDS_AHEAD", "FLLIPER_FORMHP_LATE_RECORD", "FLLIPER_FORMHP_PD", "FLLIPER_FORMHP_PD_END", "FLLIPER_FORMHP_PD_HALVES", "FLLIPER_FORMHP_PD_FEW_ROWS", "FLLIPER_FORMHP_PD_HELP", "FLLIPER_FORMHP_PD_LANES", "FLLIPER_FORMHP_PD_RANGE", "FLLIPER_FORMHP_PD_RING", "FLLIPER_FORMHP_PD_ROWS", "FLLIPER_FORMHP_PD_LINE", "FLLIPER_FORMHP_PD_CUT", "FLLIPER_FORMHP_PD_PLACES", "FLLIPER_FORMHP_PD_LINE_ROWS", "FLLIPER_FORMHP_PD_LINE_RING", "FLLIPER_FORMHP_PD_PLACE", "FLLIPER_FORMHP_PD_STAY", "FLLIPER_FORMHP_PD_GUESTS", "FLLIPER_FORMHP_PD_SHELF", "FLLIPER_FORMHP_PD_SHELF_LEAVES_GIB", "FLLIPER_FORMHP_PAGED_TO_CPU", "FLLIPER_FORMHP_LANDED", "FLLIPER_FORMHP_LANDED_EARLY", "FLLIPER_FORMHP_LEND_ZERO_ONCE", "FLLIPER_EXL3_DENSE_UNPACK_ROWS", "FLLIPER_FORMHP_PFHYB_FIRST", "FLLIPER_FORMHP_PFHYB_RANGES", "FLLIPER_DS41_SEARCH", "FLLIPER_DS41_PROMPT_KERNEL", "FLLIPER_DS41_FAST_PRODUCTS", "FLLIPER_FORMHP_HEAT_ORDER", "FLLIPER_FORMHP_HEAT_DIRECT", "FLLIPER_FORMHP_LENT_HEAT", "FLLIPER_FORMHP_PROMPT_FIRST", "FLLIPER_DS41_TOPK", "FLLIPER_DS41_SEARCH_FP4", "FLLIPER_DS41_STREAMS", "FLLIPER_DS41_KV_LEAVES", "FLLIPER_FORMHP_CARDS_KEEP_GIB")
#: every new switch that is read while the server runs stands here from its first commit on, and a test sees to it (test_formhp_runtime_switches_1224)

#: FLLIPER_FORMHP_STATE_ONLY_READ=0 (managers/scheduler._formhp_state_read_open, every waiting prompt): the store is asked for the K/V beside the one missing state, as before
#: FLLIPER_FORMHP_EDIT_READERS=0 (formhp_swap_cascade._edit_readers, every live edit of the exchange in an idle step): the step waits for the whole card again, a recurrent state on its way to the host too
#: FLLIPER_FORMHP_V100_FRESH_ASK=0 (formhp_peer_vramask.member_free_mib, a planning event behind a pause): a V100 whose figure is too old counts 1 MiB free, the first pass runs 64 rows, as before
#: FLLIPER_FORMHP_ANCHOR_KNOWN=0 (mem_cache/anchor_async_read.known_on, every question whose text is in the tree further than its state): the disk is asked for a state no directory names, the question waits
#: FLLIPER_FORMHP_NEXT_QUESTION=0 (formhp_vram_haus.next_question_tick, every KV tick that finds the item short): the next short question's place is not made before it comes, it borrows, as before
#: FLLIPER_FORMHP_SHORT_REST=0 (formhp_scheduler_hooks.short_rest_width, every prompt's pass; measure_ahead, every turn beside the C++ rounds): a pass of a few rows is sized like any other, the pass before it
#: measured in front of it, as before
#: FLLIPER_FORMHP_PFGAP_WHERE=0 / 1 (formhp_pfgap_where, every pause in front of a prompt's piece): nothing / where the scheduler's thread stands in it, 250 looks a second
#: FLLIPER_FORMHP_SAME_AGAIN=0 (formhp_scheduler_hooks.same_again_width, every pass of a prompt behind its first): the width and the room of every piece are worked out anew, as before
#: FLLIPER_FORMHP_SMALL_PASS_ROWS=<n> (formhp_chunk_fit.small_pass_rows, every time the item is priced; 1024; without a figure here up to 2 816, the widest FLLIPER_FORMHP_TOOK_PRICE has measured, for 1 536 MiB at most):
#:   rows of the question that finds its place without a loan; about a level of the 5090's experts for 450 rows at the prices of before
#: FLLIPER_FORMHP_TOOK_PRICE=0 (formhp_chunk_fit.took_price_on, every price of a pass): a pass of 65 to 4 096 rows is priced by the rules of before again, not by what such passes took in this run.
#: DeepSeek-V4.1: not for a server that serves -- those rules follow the passes it began with, and had 3 136 rows at 1 187 MiB that took 1 658 and found no more
#: FLLIPER_FORMHP_PRICE_LEAST=0 (formhp_chunk_fit.price_least_on, every price of a pass; the Qwen and the 95B): a price may fall as low as the passes of this run say again, whatever such passes took in the starts before
#: FLLIPER_HICACHE_L3_CHECK_THREADS=1 (mem_cache/hicache_storage, every recurrent state read back from the disk; 8): one thread checks it, in three passes over its bytes, as before
#: FLLIPER_HICACHE_L3_READ_DIRECT=0 (mem_cache/hicache_storage, every read of the disk store; 1): through the page cache, as before
#: FLLIPER_HICACHE_L3_PAGE_SUM=0 (mem_cache/storage/file/pageio, every batch of pages from or to the disk store; 1): K/V and index pages are written without a checksum, and none is checked, as before
#: FLLIPER_HICACHE_L3_READ_THREADS=<n> (the same; 16): how many C threads read at a time; 1 = one, through the page cache
#: FLLIPER_FORMHP_L3D_PERSIST (by its prefix) = 0 / 1 / 2 (mem_cache/l3_own_requests.mode, every pass of the write-behind): nothing / what real conversations compute / everything goes to the disk; 1
#: FLLIPER_FORMHP_PENALTY=0 (speculative/formhp_penalties.switch_on, every round): the host counts for the penalties, once a round, as before -- for requests that begin afterwards; a server started with 0 has no tables, 1 takes a start. Off and on again: a request that runs keeps the count it had, without the tokens in between
#: FLLIPER_FORMHP_PENALTY_DRAFT=0 (speculative/formhp_penalties.draft_on, every round of an MTP head): it proposes without the penalties, as before
#: FLLIPER_FORMHP_MATCH_AGAIN=0 (formhp_scheduler_hooks.match_again, every prefill pass that is sized): whoever waited behind another request's pass is sized by the match of its arrival, as before
#: FLLIPER_FORMB_SYSTEM_STATE=0 (pdflip/turn_anchor.req_system_pos, every prompt that starts from nothing): no recurrent state inside its system message, as before
#: FLLIPER_PDFLIP_D_TWIN_RESULT_FIRST=0 (pdflip/d_twin_pass.result_first, every prefill pass somebody waits behind): who waits for its twin's pass is planned beside it, from the tree of before, as before
#: FLLIPER_FORMHP_LIVE_AUDIT_SLICE=0 (layers/moe/formhp_live_audit, every audit of the live experts against host storage): all its homes in one go, the exchange stands for 0.5 to 1 s, as before
#: FLLIPER_FORMHP_LIVE_AUDIT_SWEEP_MIN=<5090>,<others> (30,120): in how many minutes every live expert has been looked at once; _S (30) / _N (2): the seconds between two audits / homes a tier at the least
#: FLLIPER_FORMHP_XCHG_ROUND_REST=0 (formhp_bufswap_exec.round_rest_on, every round): the exchange of experts beside a round ends when the round is over, whatever the host has to do behind it before it can launch the next one, as before
#: FLLIPER_PDFLIP_D_TWIN_RUNNING=0 (pdflip/d_twin_pass.running_first, every turn of the loop with a prompt's pass on the card; R2z): who comes while that pass computes its beginning is planned beside it and
#: computes the beginning again, as before
#: FLLIPER_PDFLIP_D_TWIN_PASS=0 (pdflip/d_twin_pass.enabled, every prompt the adder looks at): two waiting prompts with the same beginning are computed in one pass, each whole
#: FLLIPER_FORMHP_TWIN_ROOM=0 (formhp_scheduler_hooks.twins_behind, every prefill pass that is sized): room is lent for a prompt that waits behind its twin's pass, too, as before
#: FLLIPER_FORMHP_PF_RANGES_PROBE_EVERY=0 (formhp_pf_overlap.RangePolicy, every cut in ranges): no pass is cut in one range more than the rule says, to measure it; <n> = one in so many
#: FLLIPER_FORMHP_KV_RESERVE_RELEASE_SHARE=1 (formhp_kv_elastic.release_share, every tick with host rows to give back; 0.1): the release takes the scheduler's thread as often as it comes by, a host give goes in front
#: of somebody's first token, as before
#: FLLIPER_FORMHP_PEER_QUIET_S / _PEER_SILENT_S (formhp_devorder.quiet_s, formhp_exchange.silent_s, every prompt pass; 10 / 60): the seconds after which a partner card's silence is said / ends the pass
#: FLLIPER_FORMHP_TABLE_ROUND=0 (formhp_control.table_round_on, every change of the expert table): a record names its round only where its sender does, and only those answers are compared
#: FLLIPER_MAMBA_SLOT_ZERO_FILL=0 (mem_cache/memory_pool.slot_zero_fill_on, every admitted request): the recurrent states of its slot are emptied by an index-put again, not by the fill kernel
#: FLLIPER_FORMHP_PF_OWN=0 | <n> | auto (layers/moe/formhp_pf_own.setting, every wide prompt pass): none / that many of the 5090's own experts a layer are computed by the partner cards / as many as the passes' own
#: times say
#: FLLIPER_FORMHP_FLAG_VIEW=0 (formhp_exchange, every wait of a 3080's thread): the words of its window are copied off the card again, behind its own answers
#: FLLIPER_FORMHP_KVS_WIDE_WAY=0 (formhp_kvstream.wide_way_on, every width decision): the way a wide pass's earlier keys and values take is told by the cells ALL passes' picks named, short questions
#: included, as before
#: FLLIPER_FORMHP_COPY_AGAIN=0 (mem_cache/copy_again, every sweep over the tree; 3): a node is copied from the card to the host RAM as often as it counts as not saved, as before; <n> = that many copies between two uses
#: FLLIPER_FORMHP_L3_ROOM=0 (mem_cache/l3_secured, every pass of the write-behind): a page in host RAM whose file the disk store's cap took is written again every time, not once, as before
#: FLLIPER_FORMHP_L3_PASS_FIRST=0 (mem_cache/l3_pass_first, every slice of the write-behind and every batch of the evictor): the disk store writes and deletes beside a prompt that is computed, as before
#: FLLIPER_FORMHP_L2_ROOM=0 (mem_cache/l2_room, whenever somebody needs places in host RAM): pages whose copy lies on the disk do not make room for a chunk of a prompt, nor any that have left the card for a turn's end, as before
#: FLLIPER_FORMHP_PIN_LOCK=0 (formhp_pin_lock, looked at once a second in every rank): the page-locked shared host memory is let go for the kernel's memory compaction again, as before; 1 = locked again
#: FLLIPER_FORMHP_ROUTER_F32=1 (layers/moe/formhp_router_f32, in front of every pass and round the scheduler launches): the experts are picked from the router's scores in float32, 0 = rounded to BF16
#: FLLIPER_FORMHP_PF_RELIEF_TELL=0 (formhp_pf_relief, every prompt pass's first window): the 3080s are not told that a pass hands nothing over and take one of several sub-chunks by hand, as before
#: FLLIPER_FORMHP_L3_OWN_RIDS=<beginnings, comma> (mem_cache/l3_own_requests.own, every request): the rids that are measurements of our own
#: FLLIPER_FORMHP_PF_RELIEF_MIN_CHUNKS=<n> (formhp_pf_relief, every prefill pass's first window; 2): a pass of fewer sub-chunks of 2 048 rows is not relieved -- the V100s compute their experts themselves, nobody loads any
#: FLLIPER_FORMHP_PEER_COLD_PASS=1 (formhp_peer_cold.pass_way, every prefill pass's first window; auto): the cold experts of every pass are dealt over the shared file again, the 3080s' pieces run from Python; 0 = of none, also where no Marlin ring is shared
#: FLLIPER_FORMHP_PF_RELIEF_ALL_ROWS=<n> (formhp_pf_relief.all_rows, every prefill pass's first window; 12000): a pass of at least so many rows is sat out by all relieved V100s, a narrower one by the one behind the slowest link alone; 0 = by all, wherever they can
#: FLLIPER_FORMHP_PF_RELIEF_FROM_ROWS=<n> (formhp_pf_relief.from_rows, every prefill pass's first window; 0, the Qwen 4097): a narrower pass is not relieved, every V100 computes what it holds; 0 = FLLIPER_FORMHP_PF_RELIEF_MIN_CHUNKS alone says it
#: FLLIPER_FORMHP_PF_RELIEF_COLD_FROM=<n> (formhp_pf_relief.cold_from, every prefill pass's first window; 128): a pass in which no V100 is relieved hands its experts of host RAM to the 3080s where that spares the 5090
#: at least so many; 0 = never, the 5090 loads them, as before. FLLIPER_FORMHP_PF_RELIEF_AHEAD=0 (ahead_on, the same moment): such a pass copies ahead what the last relieved one had left the 5090, as before
#: FLLIPER_FORMHP_PF_RELIEF_PRICE=0 (formhp_pf_relief.price_on, every prefill pass's first window): both limits stay at their start values instead of following what the passes of this run take either way
#: FLLIPER_FORMHP_PF_RELIEF_BY_SHARE=0 (formhp_pf_relief.by_share_on, the same moment): the lower limit is held against the pass's rows alone, not against the lookups the V100 behind the slowest link is going to compute
#: FLLIPER_FORMHP_FRONT_QUICK=0 (formhp_fast_intake.quick; the front looks at this file itself): a long new piece goes to the tokenizer's library as one batch, a text nobody reads is made on every turn
#: FLLIPER_FORMHP_GDN_PROMPT_ONE_ROWS=256 (layers/gdn_prompt.takes, every mixer of a prompt pass; 32): a question alone stays with the chain below 256 rows, and so does a whole pass with one such request in it, as before
#: FLLIPER_FORMHP_PFGRAPH_GDN_PROMPT=0 (layers/gdn_prompt.recorded_on, every mixer of a recorded prompt pass): today's chain computes it inside the same break
#: FLLIPER_FORMHP_PFGRAPH_REPLAY=0 (formhp_pfgraph.replay_on, every prompt pass): it runs from Python although its width is recorded
#: FLLIPER_FORMHP_SCHED_CORE_LEAVE=0 (formhp_sched_core.leave_core, every thread scheduler-main starts): it stays on scheduler-main's core until the guard's sweep
#: FLLIPER_FORMHP_STATE_WRITE_SPREAD=0 (mem_cache/pool_host/arena_mamba_pool, every write of a recurrent state to the host): one worker of the copy kernel carries the whole state again, as before
#: FLLIPER_FORMHP_NO_ANSWER_S (formhp_kv_elastic, every tick a partner card owes an answer): the seconds until the waiting requests are told so
POLL_S = 0.5
#: (409) the test force of the file and when it lapses
FORCE_KEY = PREFIX + "FORCE_FIRST_N"
FORCE_LAPSE_ENV = PREFIX + "SWITCH_FORCE_LAPSE"
FORCE_TTL_ENV = PREFIX + "SWITCH_FORCE_TTL_S"
FORCE_TTL_DEFAULT_S = 1800.0
UNTIL_KEY = "valid_until"
_IMPORT_T = time.time()

_ST: Dict[str, Any] = {"sig": None, "boot": {}, "set": {}, "thread": None, "applied": 0, "label": ""}
_LOCK = threading.Lock()


def path() -> str:
    return str(os.environ.get(FILE_ENV, DEFAULT_FILE) or "")


def _short(k: str) -> str:
    """A switch's name in the lines: the PF2b prefix dropped (as before), the L3D prefix kept short (``L3D_PERSIST``)."""
    if k.startswith(PREFIX):
        return k[len(PREFIX):]
    # nemochonk-1222: a name without the FORMHP prefix whole -- it lost its first 15 letters (FLLIPER_ML5_W8A16_PREFILL_KERNEL read "16_PREFILL_KERNEL"),
    # and a tool that waited for its switch's name in the line waited in vain
    return k[len("FLLIPER_FORMHP_"):] if k.startswith("FLLIPER_FORMHP_") else k


def label() -> str:
    """The label of the switches in force ("" = the boot's)."""
    return str(_ST.get("label") or "")


def _now() -> float:
    return time.time()


def _proc_start() -> float:
    """(409) When this process started (epoch seconds): /proc's start time of the process; this module's import when that cannot be read
    or reads later than the import (a container whose /proc shows another boot time)."""
    v = _ST.get("t0")
    if v is not None:
        return float(v)
    t0 = _IMPORT_T
    try:
        with open("/proc/self/stat", encoding="ascii", errors="replace") as f:
            ticks = int(f.read().rsplit(")", 1)[1].split()[19])               # field 22: starttime, clock ticks since the machine's boot
        with open("/proc/stat", encoding="ascii", errors="replace") as f:
            btime = next(int(ln.split()[1]) for ln in f if ln.startswith("btime"))
        t = btime + ticks / float(os.sysconf("SC_CLK_TCK"))
        if 0.0 <= _IMPORT_T - t < 30 * 86400.0:
            t0 = t
    except Exception:  # noqa: BLE001 -- the import time stands
        pass
    _ST["t0"] = t0
    return t0


def _force_ttl_s() -> float:
    raw = str(os.environ.get(FORCE_TTL_ENV, "") or "").strip()
    try:
        return max(0.0, float(raw)) if raw else FORCE_TTL_DEFAULT_S
    except ValueError:
        return FORCE_TTL_DEFAULT_S


def force_lapse(sig: Optional[Tuple[float, int]], obj: Optional[Dict[str, Any]], now: Optional[float] = None) -> str:
    """(409) "" = the file's force stands (or it names none); else WHY it counts as 0 -- the kind first (boot / valid_until / ttl)."""
    if sig is None or not obj:
        return ""
    if str(os.environ.get(FORCE_LAPSE_ENV, "1")).strip().lower() in ("0", "false", "off", "no"):
        return ""
    try:
        n = int(str(obj.get(FORCE_KEY, "")).strip() or 0)
    except ValueError:
        return ""
    if n <= 0:
        return ""
    now = _now() if now is None else float(now)
    mtime, t0 = float(sig[0]), _proc_start()
    if mtime < t0:
        return f"boot: written {t0 - mtime:.0f} s before this process started (the force of another boot)"
    until = obj.get(UNTIL_KEY)
    try:
        until = float(until) if until is not None else None
    except (TypeError, ValueError):
        until = None
    if until is not None and now > until:
        return f"valid_until: the file's own end passed {now - until:.0f} s ago"
    ttl = _force_ttl_s()
    if ttl > 0.0 and now - mtime > ttl:
        return f"ttl: the file is {now - mtime:.0f} s old, a force lives {ttl:.0f} s ({FORCE_TTL_ENV})"
    return ""


def _read(p: str) -> Tuple[Optional[Tuple[float, int]], Optional[Dict[str, Any]], str]:
    """-> (the file's signature or None without a file, its object or None, why it could not be read)."""
    try:
        st = os.stat(p)
    except OSError:
        return None, None, ""
    sig = (float(st.st_mtime), int(st.st_size))
    try:
        with open(p, encoding="utf-8") as f:
            obj = json.load(f)
    except (OSError, ValueError) as exc:
        return sig, None, f"{type(exc).__name__}: {str(exc)[:80]}"
    if not isinstance(obj, dict):
        return sig, None, "not a JSON object"
    return sig, obj, ""


def apply(where: str = "poll") -> Dict[str, Optional[str]]:
    """Look at the file; when it changed (or went away), set / restore the switches. -> {name: new value or None = boot value back} of THIS call."""
    p = path()
    if not p:
        return {}
    sig, obj, why = _read(p)
    lapse = force_lapse(sig, obj)
    key: Any = (sig, lapse.split(":", 1)[0]) if lapse else sig     # (409) the same file is applied again the moment its force lapses
    with _LOCK:
        if key == _ST["sig"]:
            return {}
        _ST["sig"] = key
        if sig is not None and obj is None:
            logger.warning("%s %s: the file %s is not readable (%s) -- the switches stay as they are", MARK, where, p, why)
            return {}
        want: Dict[str, str] = {}
        refused = []
        lab = ""
        for k, v in (obj or {}).items():
            if k == "label":
                lab = str(v)
            elif k == UNTIL_KEY:
                continue
            elif isinstance(k, str) and (k.startswith(PREFIXES) or k in NAMES) and k != FILE_ENV and v is not None:
                want[k] = str(v)
            elif v is not None:
                refused.append(str(k))
        if lapse and FORCE_KEY in want:
            logger.warning("%s %s pid=%d FORCE NOT TAKEN: the file's %s=%s is a test's force and has ended -- %s. It counts as 0, the other "
                           "switches of the file stand; write the file again to force (%s=0 = a force stands as long as the file names it; "
                           "formhp-pf2b-forcelapse-1130 (409))", MARK, where, os.getpid(), FORCE_KEY[len(PREFIX):], want[FORCE_KEY], lapse,
                           FORCE_LAPSE_ENV)
            want[FORCE_KEY] = "0"
        changed: Dict[str, Optional[str]] = {}
        boot, cur = _ST["boot"], _ST["set"]
        for k, v in want.items():
            if k not in boot:
                boot[k] = os.environ.get(k)
            if os.environ.get(k) != v:
                os.environ[k] = v
                changed[k] = v
            cur[k] = v
        for k in [k for k in cur if k not in want]:
            del cur[k]
            b = boot.get(k)
            if b is None:
                if k in os.environ:
                    del os.environ[k]
                    changed[k] = None
            elif os.environ.get(k) != b:
                os.environ[k] = b
                changed[k] = None
        _ST["label"] = lab
        _ST["applied"] = int(_ST["applied"]) + 1
    logger.info("%s %s pid=%d label=%s: %s%s (in force: %s; a switch that is not named has its boot value)", MARK, where, os.getpid(), lab or "-",
                ", ".join(f"{_short(k)}={'<boot>' if v is None else v}" for k, v in sorted(changed.items())) or "nothing changed",
                f"; NOT taken (no {PREFIX}* / {PREFIXES[1]}* name, not one of {', '.join(NAMES)}): {', '.join(sorted(refused))}" if refused else "",
                ", ".join(f"{_short(k)}={v}" for k, v in sorted(want.items())) or "none")
    return changed


def start() -> bool:
    """The poll thread of this process (once; daemon). -> True when it runs. pd63b: every call names the thread and its
    file in one line -- without a file apply() writes nothing, so a boot log showed no sign of the thread (the Mistral server reads
    karte/serve/evidence-betrieb/pf2b-switches.json; a tool that wrote the NF server's file looked like a missing thread)."""
    p = path()
    if not p:
        logger.info("%s poll thread off pid=%d (%s empty)", MARK, os.getpid(), FILE_ENV)
        return False
    with _LOCK:
        t = _ST.get("thread")
        if t is not None and t.is_alive():
            logger.info("%s poll thread running pid=%d file=%s (%s)", MARK, os.getpid(), p, "present" if os.path.exists(p) else "absent")
            return True

        def run() -> None:
            while True:
                try:
                    changed = apply("poll")
                    if changed:
                        # formhp-pincensus-1126 (280): FLLIPER_FORMHP_PF2B_PIN_CENSUS=<new text> asks every rank's process what holds its
                        # page-locked host memory (one line set per process; here, on the poll thread)
                        from flliper.srt import formhp_pin_census as _pc

                        _pc.on_switches(changed)
                        from flliper.srt import formhp_pass_profile as _pprof    # nemochonk-1222: the named steps of the next short passes, timed

                        _pprof.on_switches(changed)
                        ct = sys.modules.get("flliper.srt.layers.moe.formhp_cpu_tier")     # cpu-input-1228: how the processor's runs are cut
                        if ct is not None:
                            ct.on_switches(changed)
                except Exception:  # noqa: BLE001 -- a test aid never ends a process
                    logger.warning("%s poll raised", MARK, exc_info=True)
                time.sleep(POLL_S)

        t = threading.Thread(target=run, name="pf2b-switches", daemon=True)
        _ST["thread"] = t
        t.start()
    logger.info("%s poll thread started pid=%d file=%s (%s)", MARK, os.getpid(), p, "present" if os.path.exists(p) else "absent")
    return True


def reset_for_tests() -> None:
    with _LOCK:
        for k, b in list(_ST["boot"].items()):
            if b is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = b
        _ST.update(sig=None, boot={}, set={}, applied=0, label="")
        _ST.pop("t0", None)
