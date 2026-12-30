# Defaults per model

[← README](../../README.md)

Four mixture-of-experts models share this code: Qwen3.8-Flash-Next, Mistral 5 Nano 95B, Mistral 5 Flash
422B and DeepSeek-V4.1-Flash. Each was tuned on its own. In the code nearly every switch is on. For a model it stays off until it has
been measured on that model.

The tables say what holds when a model is started with its script in `scripts/serve/`. Most of the exceptions
are in [`formhp_model_switches.py`](../../python/flliper/srt/formhp_model_switches.py). A server
started with `FLLIPER_FORMHP=1` recognises the model by its checkpoint and sets these values before anything
reads them. The log line `FORMHP-MODEL-SWITCHES` names them.

* Where that module and a start script differ, the value here is the script's: the module sets only what the start
  has not set. A start without the script gets the module's value.
* Your own value always wins, for example `-e FLLIPER_FORMHP_SHORT_READ=0`, or with a start script
  `EXTRA_ENV="FLLIPER_FORMHP_SHORT_READ=0"`.
* A dash means: the default of the code.
* The Flash 422B took over most of the other models' rules at once. The module still lists its earlier values for these,
  but no longer sets them. `FLLIPER_FORMHP_TAKEN_OVER=0` brings them back.
* DeepSeek-V4.1-Flash has no values in that module. Its column is what its start script sets
  ([`deepseek-v4.1-flash.sh`](../../scripts/serve/deepseek-v4.1-flash.sh)); what it sets beyond these switches stands in a section of its own below.
* To move a model to the default of the code, measure the switch there, then delete its line in the module or in the
  start script, and its value here. A test keeps the page, the module and the four scripts in step.

The tables leave out how every name begins: `FORMHP_SHORT_READ` is the variable `FLLIPER_FORMHP_SHORT_READ`.

## Memory and where the experts live

| Switch | What it does | Code | Flash-Next | Nano 95B | Flash 422B | DeepSeek V4.1 |
|---|---|---|---|---|---|---|
| `FORMHP_PASS_BEHIND` | What a prompt's pass of one chunk took is read, learnt and written behind the launch of the next round, not in front of its answer's first token (8 to 10 ms), for a model whose rounds wait for each other. 0 = in front of it | 1 | – | – | – | – |
| `FORMHP_RECORD_FIRST` | Experts that change places can be switched over after every round of an answer; 0 = after every second round. With this, `FORMHP_RAM_FAR` and `FORMHP_PEER_RAM_LANE` on together DeepSeek V4.1 took some 10 % longer for an answer | 0 | – | – | – | – |
| `FORMHP_RAM_FAR` | An expert that moves between the main card and host RAM the driver has not registered goes through 85 MiB of registered memory, on a thread of its own; 0 = the driver copies it inside the call, and the round waits | 1 | 0 | – | – | – |
| `FORMHP_PEER_RAM_LANE` | The same for the other cards: such an expert goes over a lane of the exchange's own engine; 0 = the driver copies it inside the call, and the card's round waits | 0 | – | – | – | – |
| `FORMHP_CHUNK_NEED` | Price a wide prompt pass by the last passes, not by the worst one since the start | 1 | – | 0 | 0 | – |
| `FORMHP_CHUNK_NEED_FIXED_PART` | What a pass takes beyond its plan is a fixed part; it does not grow with the rows | 1 | 0 | – | – | – |
| `FORMHP_CHUNK_SHORT` | Price a pass of at most 64 rows by the last ones of its kind | 1 | – | 0 | 0 | – |
| `FORMHP_TOOK_PRICE` | Price a pass of 65 to 4,096 rows by what such passes took since the start | 1 | – | 0 | – | – |
| `FORMHP_SHORT_REST` | A pass of at most 128 rows is not sized anew when the last ones of its kind fit; a wide pass is measured while nobody waits | 1 | – | – | – | – |
| `FORMHP_SAME_AGAIN` | A long prompt's pieces between its first and its last take the width and the room worked out for one of them, as long as nothing changed; every eighth is worked out anew | 1 | – | – | – | – |
| `FORMHP_SMALL_PASS_ROOM` | Keep room for the next short pass when spare memory goes to experts | auto | – | – | – | – |
| `FORMHP_SOFT_LINE` | A pass with a known price may use the reserve of about 1 GB, down to the hard limit | 1 | – | – | – | – |
| `FORMHP_PFPOOL_BOOT_SEED` | Price the first wide pass after a start by what earlier starts measured | 1 | – | – | – | – |
| `FORMHP_SEAT_NEXT_PASS` | Open a request slot only where the next small pass still fits | 1 | – | – | – | – |
| `FORMHP_ROOM_VA` | Map the expert rows a prompt may borrow a second time, so that borrowing unmaps nothing | 1 | 0 | 0 | 0 | – |
| `FORMHP_ROOM_VA_NEED` | With `FORMHP_ROOM_VA`: of what a prompt borrows only so much is unmapped as the driver lacks for the pass; without it always 1,200 MiB | 1 | 0 | 0 | 0 | – |
| `FORMHP_KV_RESERVE_RELEASE_SHARE` | Share of the scheduler's thread for giving unused host RAM back while requests run; below 1 a small shortage also waits behind a first token | 0.1 | – | – | – | – |
| `FORMHP_PEER_ROOM_HARD_LINE` | Ask a partner card for room above its hard limit, not above the 1 GB reserve | 1 | – | – | – | – |
| `FORMHP_HOST_LAYER_FLOOR` | Fewest experts per layer on the main card; empty = derived, 1 = no bound | (empty) | – | 1 | 1 | – |
| `FORMHP_MOVE_FIRST` | Move experts to a partner card before the main card gives up their rows | 1 | – | – | – | – |
| `FORMHP_AHEAD_COPY` | Keep copies of the next experts to be evicted on a partner card | 1 | 0 | – | – | – |
| `FORMHP_PROMO_RULE` | How experts are ranked for an exchange between the main card and the partner cards: `estimate`, `looks`, or `share` = by the rank the exchange with host RAM goes by (DeepSeek-V4.1's start script sets it; a model without experts in host RAM keeps no such rank, goes by `looks` then and says so) | estimate | – | – | looks | share |
| `FORMHP_XCHG_ONE_CALL` | One call decides a whole scan of the exchange of experts. It goes by the rank `share`, so it acts for DeepSeek-V4.1 alone; where it does not, the steps decide one by one as before, and the log says why (`FORMHP-XCHG-ONE-CALL not used`) | 1 | – | – | – | – |
| `FORMHP_PROMO_PRICE_MS` | Time an exchange has to earn back, in ms | 0.1 | 0 | – | – | – |
| `FORMHP_PROMO_EVEN` | Cards of the same speed share the exchanges of a layer evenly | 1 | – | – | – | – |
| `FORMHP_HEAT_FEED_EVERY` | Decode rounds launched one by one report the experts they used every so many rounds; 0 = only in a pause | 8 | 0 | 0 | – | – |
| `FORMHP_EDIT_READERS` | A table edit waits for the rounds that may still read, not for the whole card | 1 | – | – | – | – |
| `FORMHP_BUFSWAP_BATCH` | Exchange experts for all layers in one step behind the round's launch | 1 | – | – | 0 | – |
| `FORMHP_BUFSWAP_DIRECT_ONLY` | Exchange experts from card to card or not at all, never through host RAM | 1 | – | – | 0 | – |
| `FORMHP_BUFSWAP_PREFILL_XCHG` | Experts change places between the pieces of a long prompt, too, among partner cards and host RAM | 0 | – | – | 1 | 1 |
| `FORMHP_STAGE_WHEN_USED` | Keep 256 MiB for packets of an expert exchange only once one has lain on the main card | 1 | 0 | 0 | 0 | – |
| `FORMHP_WEIGHTS_OWN_POOL` | Keep the weights in a memory pool of their own, whose free blocks never go back to the card | 0 | – | 1 | – | – |
| `FORMHP_FILL_KEEP` | Experts that were on their way back to the main card when the next prompt stopped them stay there as far as they were copied; 0 = the copies are thrown away | 1 | – | 0 | 0 | – |
| `FORMHP_LEND_ROWS` | Fill memory that is idle during decode with extra experts | 1 | 0 | – | – | – |
| `FORMHP_PARTNER_LEND` | The memory a partner card keeps for loading a prompt's experts holds extra experts until a prompt needs it | 1 | 0 | – | – | – |
| `FORMHP_PEER_RING_AIR_MIB` | MiB a partner card leaves free above its hard limit when it loads a prompt's experts; 624 = the reserve of about 1 GB, as before | 100 | 624 | 624 | – | – |
| `FORMHP_LEND_ROWS_REST` | Beside lent expert rows stays free what prompts and decoding were seen to take; 0 = fixed amounts | 1 | – | – | – | – |
| `FORMHP_LEND_PAUSE` | While nobody writes, the experts in lent memory make room for the next prompt, as much as one of the last three took; 0 = when the prompt is there, which waits for it | 1 | – | – | 0 | – |
| `FORMHP_LEND_ZERO_ONCE` | When that memory is made ready again behind a prompt, the card is waited for once a row in every layer, not after every new page | 1 | – | – | – | – |
| `FORMHP_KVINDEX_ELASTIC` | The index of the K/V cache grows and shrinks in a memory range of its own | 1 | 0 | – | – | – |
| `FORMHP_KEYS_REST` | The index keys of a conversation that rests wait in host RAM and are back on the card before they are read | 1 | – | – | – | – |
| `FORMHP_KEYS_REST_HOLD` | While this file exists none of them leaves and those that rest come back | `/var/lib/htsglang/evidence/keys-rest.hold` | – | – | – | – |
| `FORMHP_EXTERNAL_FLOOR_DROP` | A slow extra card that would hold one expert per layer holds none | 1 | 0 | – | – | – |
| `FORMHP_STREAM_RESERVE` | CUDA never hands out the compute stream a second time | 1 | – | – | – | – |
| `FORMHP_STAY_RESIDENT` | The processes that take requests and write answers keep what they use in RAM, also on a host that is short of it | 1 | 0 | – | – | – |

## Reading a prompt

| Switch | What it does | Code | Flash-Next | Nano 95B | Flash 422B | DeepSeek V4.1 |
|---|---|---|---|---|---|---|
| `FORMHP_PF_RANGES_PROBE_EVERY` | Try one range more in every so many prompt passes; 0 = never | 0 | – | – | – | – |
| `FORMHP_PF_OVERLAP_MIN_RANGE_ROWS` | Fewest rows of the second range when a pass is cut in ranges; -1 = half a piece of the exchange (1,024) | -1 | 2048 | – | 768 | 768 |
| `FORMHP_PF_OVERLAP_TURN` | Passes that save a state in the middle are cut in ranges, too | 1 | – | – | – | – |
| `FORMHP_PF_OVERLAP_LOGPROB` | A pass that is asked for the probabilities of its prompt is cut in ranges, too | 1 | – | – | – | – |
| `FORMHP_PFSEND_ASIDE` | Partner cards send results on a separate stream while they compute on | 1 | – | 0 | 0 | – |
| `FORMHP_FLAG_VIEW` | A partner card's processor reads the flags in the card's own window, not a copy that waits behind the card's results | 1 | – | – | – | – |
| `FORMHP_PF_OWN` | In a wide pass the partner cards compute some of the main card's own experts; `auto` = as many as the passes' times say | auto | 0 | 0 | 0 | – |
| `FORMHP_SEATPUT` | Pack the rows for a partner card with two kernels instead of about twenty | 1 | – | 0 | 0 | – |
| `FORMHP_SEATPUT_BLOCKS` | ... on so few blocks of the main card that the rest of it computes on; `auto` = the number the boot measured | auto | 0 | 0 | 0 | – |
| `FORMHP_PEER_COLD_PASS` | Does a prompt pass deal its experts from host RAM to the partner cards over the shared file; `auto` = not where they get them from the shared Marlin ring, nor while no expert lies in host RAM; 1 = always | auto | – | – | – | – |
| `FORMHP_SEND_WINDOW` | One call queues all requests of a prompt pass to the partner cards; a number above 1 = only passes of up to that many rows | 1 | – | – | – | – |
| `FORMHP_PEER_LINK_PROBE` | Measure the link of every partner card behind the second driver with a short copy at the start; its rate and its price per window follow | 1 | – | – | – | – |
| `FORMHP_PFEXPERTS` | W4A16 kernel made for the experts of a prompt pass | auto | – | 0 | 0 | – |
| `ML5_EXPERTS_PREFILL_KERNEL` | The kernel for the main card's own experts in a prompt pass: `marlin`, `halves` (each value as two FP8 numbers) or the faster of the two, measured at the start | auto | – | marlin | – | – |
| `FORMHP_COLD_BESIDE` | Experts streamed from host RAM join the card's own call | auto | – | – | – | – |
| `FORMHP_COLD_PLAN_FIRST` | The table of a layer's streamed experts goes to the card before the experts | 1 | – | 0 | – | – |
| `FORMHP_KVS_ROLL` | The K/V prefix comes from host RAM once per layer and pass, not once per range | 1 | – | – | – | – |
| `FORMHP_KVS_ROLL_AHEAD` | ... and is copied while the layers before it compute | 1 | – | 0 | 0 | – |
| `FORMHP_KVS_AHEAD_GATHER` | ... also when the prefix lies in many pieces: a small kernel reads it beside the other work | 1 | 0 | – | – | – |
| `FORMHP_KV_FEW_PIECES` | Take the pages of a prompt's K/V from as few stretches of the pool as possible | 1 | 0 | – | – | – |
| `FORMHP_CHUNK_SERIES_WIDTH` | A later piece of a long prompt may use the reserve of about 1 GB as long as it fits the kept pool | 1 | 0 | 0 | – | – |
| `FORMHP_CHUNK_WHOLE_REST` | The rest of a prompt is read in one pass when it fits the card, even inside the reserve of about 1 GB | 1 | 0 | 0 | – | – |
| `FORMHP_PF_LEVEL` | In a short prompt pass the CPU and all cards share the experts in host RAM so that they finish together | 1 | 0 | – | – | – |
| `FORMHP_PAGED_TO_CPU` | Experts in host RAM that may be paged out, so that no card may read them by itself, are computed by the CPU; `routed` = in short passes alone, 0 = nowhere | 1 | – | – | – | – |
| `FORMHP_LANDED` | The ones of them that the main card does load come through page-locked memory, not through the driver's buffer, which holds the thread that serves all cards | 1 | – | – | – | – |
| `FORMHP_LANDED_EARLY` | .. and set out for it with the first experts of their layer, whose last ones they are | 1 | – | – | – | – |
| `FORMHP_PF_LEVEL_BESIDE` | What a card needs for an expert is not learned from a pass of a few rows, and for the main card held apart from what the partner cards load beside it | 1 | – | – | – | – |
| `FORMHP_ROUTED_RING` | In such a pass the main card keeps its buffers for the experts it loads from the first layer to the last and begins to load as soon as a layer's experts are shared out | 1 | – | – | – | – |
| `FORMHP_HEAT_AHEAD` | Between two layers of such a pass, when nobody reads the host's RAM, the main card brings the experts the next layer will most likely ask for; how many go by how many of the last ones were asked for | 1 | – | – | – | – |
| `FORMHP_LEVEL_KEEP` | What a card takes for an expert in such a pass is kept over a restart, so that the first short prompt is shared out like the later ones (read at the start) | 1 | – | – | – | – |
| `FORMHP_COPY_GATE` | Experts go from host RAM to a card in small pieces, so that other copies get in between | 1 | 0 | – | – | event |
| `FORMHP_PFBAL_BEST_RT` | Keep the balance of the fastest pass when a later one is slower | 1 | 0 | – | – | – |
| `FORMHP_PFBAL_COPY_HIDES` | In a wide prompt pass a partner card on a slow link is priced with the part of an expert's copy that does not run beside its work, not with the whole of it | 1 | – | – | – | – |
| `FORMHP_PFBAL_PEER_WORK` | The split of a pass learns from a partner card's own clock what an expert out of host RAM costs it | 1 | 0 | – | – | – |
| `FORMHP_PFHYB_RESCUE_EARLY` | Stream experts the CPU share missed while waiting for the partner cards | 1 | 0 | – | – | – |
| `FORMHP_QSA_PROMPT` | Sparse-attention kernel made for prompt rows; the start says when a model reads with the older one, and why; `auto` = only where it is faster | 1 | – | – | – | – |
| `QSA_TOPK_SAMPLE_FROM` | From this many scores in a row on, the sparse attention finds its best ones by a sample and one scan instead of two; 0 = never | 12288 | – | – | – | – |
| `FORMHP_DENSE_H` | Wide dense products with FP16 sums where a race against cuBLAS shows a gain | auto | – | 0 | 0 | – |
| `FORMHP_DENSE_H_BOOT` | Run that race at the start, not inside the first prompt | 1 | – | 0 | 0 | – |
| `FORMHP_PFGRAPH_BUCKETS` | Widths, in rows, at which a short prompt pass is recorded once and replayed; the plan books what the widest one holds | 64,96,128,192,256,384,512 | 96,128 | – | – | – |
| `FORMHP_PFGRAPH_MIN_GAIN` | Smallest gain for which a recorded prompt graph is used (0.1 = 10 %) | 0.0 | – | – | – | – |
| `FORMHP_LAYERPF_ANY_GAIN` | Read a long prompt in a wider window for any gain it predicts; 0 = from 10 % on | 1 | – | 0 | 0 | – |
| `FORMHP_PREPARE_NOSYNC` | Prepare the next piece of a prompt without waiting for the one the card still computes | 1 | – | – | – | – |
| `FORMHP_LAND_BOOK_ASK` | Read the card's free memory before each booking of a buffer for the partner cards' answers | 0 | – | – | – | – |
| `FORMHP_PEER_OWN_PRECISION` | Partner cards round their sums only when they send them | 1 | – | – | 0 | – |
| `FORMHP_DRAFT_TAIL` | Hand the draft model only the last windows of a prompt; 0 = every row | 2 | – | – | – | – |

## Short questions and follow-ups

| Switch | What it does | Code | Flash-Next | Nano 95B | Flash 422B | DeepSeek V4.1 |
|---|---|---|---|---|---|---|
| `FORMHP_SHORT_READ` | Read a short rest of a prompt through decode rounds; the value is the most tokens, 0 = off | no limit | 0 | – | 0 | 0 |
| `FORMHP_WIDE_ROUND` | Record one wide round of a single request for that | 1 | 0 | – | 0 | – |
| `FORMHP_SHORT_PASS` | Short prompts beside a long one get a pass of their own | 1 | – | – | 0 | – |
| `FORMHP_OUTPUT_FIRST` | Send tokens to the client before the prefix cache books them | 1 | 0 | 0 | 0 | 0 |
| `FORMHP_FIRST_TOKEN_AT_ONCE` | Hand out a prompt's first token before the next step is planned | 1 | – | – | – | – |
| `FORMHP_IDLE_CHECK_AFTER_MS` | Self-checks wait until the server has been idle for this long | 300 | 0 | – | – | – |
| `FORMHP_SEATS_PASS_WAIT_MS` | Longest wait of a prompt pass for its request slot | 500 | – | – | – | – |
| `FORMHP_SEAT_REASK_S` | Ask again for a refused request slot after this time | 1.0 | – | – | – | – |
| `FORMHP_STATE_ONLY_READ` | Read only the missing state from disk while the K/V is still in memory | 1 | – | – | – | – |
| `FORMHP_TWINS` | Of two requests with the same beginning the second waits until the first one has read it; `auto` = where the start names no group (a group has a rule of its own for this) | auto | – | – | – | – |
| `FORMHP_FRONT_QUICK` | Encode the parts of a long new text beside each other, and do not turn known tokens back into text | 1 | – | – | – | – |
| `MAMBA_SLOT_ZERO_FILL` | Empty the recurrent states of a new request with a fill kernel | 1 | – | – | – | – |
| `FORMHP_ROUND_END` | Remember the end of a round even if its answer left no state | 1 | – | – | – | – |
| `FORMHP_POOL_REBUILD` | Rebuild the free lists at the first wrong entry | 1 | – | – | – | – |

## Decode

| Switch | What it does | Code | Flash-Next | Nano 95B | Flash 422B | DeepSeek V4.1 |
|---|---|---|---|---|---|---|
| `FORMHP_WINDOW_ONE` | Compute a card's experts in one kernel start | auto | – | – | – | – |
| `FORMHP_WINDOW_ONE_UPTO` | Up to how many rows each card computes them that way, one number for each card; empty: a short race at the start decides | (empty) | 64,22,22 | – | – | – |
| `FORMHP_BRANCH_FIRST` | The branches a round waits for get the highest stream priority | 1 | – | – | – | – |
| `FORMHP_BF16_ROWS` | A kernel that streams BF16 rows takes part in the kernel race at the start | 1 | – | – | 0 | – |
| `FORMHP_GDN_ASIDE` | Update the linear-attention states beside the next draft, not before it | 1 | – | – | – | – |
| `FORMHP_ROPE_ROWS` | Fetch the rows of the rotary table once per round | 1 | – | – | – | – |
| `FORMHP_ROPE_ROWS_PROMPT` | ... and once per prompt pass | 1 | – | – | – | – |
| `FORMHP_ROPE_HOST` | ... and keep the table itself in host RAM | 1 | – | – | – | – |
| `FORMHP_SELECTOR_ACCEPT` | Accept draft tokens on the kept top-k tokens alone | 1 | – | – | – | – |
| `FORMHP_GRAMMAR_OVERLAP` | A round whose output a grammar constrains is launched before the previous result is processed | 1 | 0 | – | – | – |
| `FORMHP_CXXLOOP_GRAMMAR` | A round a grammar constrains keeps its recorded end: accept, commit and the next draft run in C++ | 1 | 0 | – | – | – |
| `FORMHP_KVS_MANY` | Find the K/V cells a round reads on many blocks of the card and store its new ones with one kernel | 1 | – | – | – | – |
| `FORMHP_TAIL_QUICK` | The kernel that adds the partner cards' results reads everything it waits for at once | 1 | – | – | – | – |
| `FORMHP_DOOR_EARLY` | The request to the partner cards asks for the CPU's last answer first, not last | 1 | – | – | – | – |
| `FORMHP_ZC_BESIDE` | The main card's kernels for experts in host RAM run beside its own experts, not behind them | 1 | 0 | – | 0 | – |
| `FORMHP_RAM_SHARE` | While decoding, the main card and the partner cards take experts in host RAM off the processor, where that ends a layer earlier | 1 | 0 | – | – | – |
| `FORMHP_RAM_SHARE_LOOK` | The server finds out whether it does: one sampled round in four goes both ways, half of its layers each. 0 = by a table of prices alone. With DeepSeek V4.1 in EXL3 and eight conversations no difference was measured | 1 | – | – | – | – |
| `FORMHP_PEER_PLAIN_ROUND` | A partner card runs a round without the kernels for experts in host RAM while the main card gives it none of them (the 422B always has some there) | 1 | – | – | 0 | – |
| `FORMHP_ROW_SAMPLER` | Sampled requests draw one token per row and accept like greedy ones | 1 | 0 | – | – | – |
| `FORMHP_MTP_RING_CELLS` | K/V cells of the MTP head: `int8` with a scale per 64 values, or `bf16`; empty = int8 | (empty) | – | – | bf16 | – |
| `ML5_LN_FUSED` | The attention index's two layer norms run as one kernel each | 1 | – | – | – | – |
| `FORMHP_SCHED_CORE_LEAVE` | A new thread leaves the scheduler's core before its first line | 1 | – | – | – | – |
| `FORMHP_LIVE_AUDIT_SLICE` | The check of the experts on the cards against host RAM reads this many, then lets the exchange go on; 0 = all in one go | 1 | – | – | – | – |
| `FORMHP_L2PF_AT_TAIL` | Read ahead into the L2 cache while the card waits for the partner cards | 1 | – | – | – | – |
| `ML5_WINDOW_RANK` | In a round the mixer goes before the experts; `ab` = it does, and the other order is recorded, too, to compare the two in a running server | 1 | – | – | ab | – |
| `ML5_DRAFT_FORK` | The draft's experts and mixer run side by side | 1 | – | – | 0 | – |
| `ML5_DVOCAB_SCREEN_KERNEL` | Kernel that screens the draft's vocabulary: `basalt`, `q8` or `fp16` | basalt | – | – | q8 | – |
| `ML5_INDEX_ROWS` | Score the attention index for four rows at once | 1 | – | – | – | – |
| `ML5_TOPK_FLASHINFER` | FlashInfer kernel for the attention's top-k | 1 | – | – | – | – |

## V100 cards

| Switch | What it does | Code | Flash-Next | Nano 95B | Flash 422B | DeepSeek V4.1 |
|---|---|---|---|---|---|---|
| `FORMHP_SEAT_ROWS` | Send a partner card only the rows that need its experts (a 3080 that computes experts out of host RAM itself gets every row, and so do the cards `FORMHP_RAM_SHARE` can give some to, in a start with it on) | auto | – | – | – | – |
| `FORMHP_SEAT_ROWS_FETCH` | ... and let it fetch only those | 1 | – | – | – | – |
| `FORMHP_TO_HOST_PUSH_MIXED` | The other partner cards write straight into the main card although a V100 cannot | 1 | – | – | – | – |
| `FORMHP_V100_ONE` | One kernel start per layer | 1 | – | – | – | – |
| `FORMHP_V100_MEND` | Read an expert again whose bytes are missing on the card | 1 | – | – | – | – |
| `FORMHP_V100_BYTES_S` | Hold the bytes of every expert on a V100 against its record once in this many seconds; 0 = never | 7200 | 60 | – | – | – |
| `FORMHP_CLASS_COST_STARTS` | What an expert costs on each kind of partner card is averaged over the last starts; 0 = as this start alone measured it | 1 | 0 | – | – | – |
| `FORMHP_V100_RUNG_MIB` | Memory planned for one decode graph, in MiB; empty = as measured | (empty) | – | 16 | 16 | – |
| `FORMHP_STAGED_KEEP` | Rows on their way to a V100 through host RAM free their memory as soon as the copy has run | 1 | 0 | – | – | – |
| `FORMHP_STAGED_FLAG_CALLBACK` | The word behind a V100's answer in a prompt pass is stored by the driver's callback once the copy is over; its thread goes on meanwhile | 1 | 0 | 0 | 0 | – |
| `FORMHP_STAGED_ROWS_DIRECT` | A V100 reads the rows of a prompt's requests out of the shared window itself, not through its thread | 1 | 0 | 0 | 0 | – |
| `FORMHP_PF_RELIEF_OVERLAP` | Other cards take over a V100's experts in overlapped prompt passes, too | 1 | – | – | 0 | – |
| `FORMHP_PF_RELIEF_SIT_OUT` | A V100 whose experts are all taken over is not asked | 1 | – | – | 0 | – |
| `FORMHP_PF_RELIEF_SIT_OUT_PART` | ... and if that works for one V100 only, the slowest is left out | 1 | – | – | 0 | – |
| `FORMHP_PF_RELIEF_SIT_OUT_COLD_N` | ... and so many experts a layer from host RAM may stay with the main card for that | 8 | – | – | 1 | – |
| `FORMHP_PF_RELIEF_HALVES` | A partner card's memory for the experts it takes over lies in two halves where more of it fits beside the exchange window | 1 | – | – | 0 | – |
| `FORMHP_PF_RELIEF_FROM_ROWS` | Fewest rows of a prompt pass from which other cards take over a V100's experts; it starts there and follows what the passes of the run take | 0 | 4097 | – | – | – |
| `FORMHP_PF_RELIEF_COLD_FROM` | A pass in which no V100 is relieved hands its experts from host RAM to the partner cards where that spares the main card at least so many; 0 = never | 128 | 0 | – | 0 | – |
| `FORMHP_PF_RELIEF_TWO` | Load the next layer's share beside the current one | 1 | – | – | 0 | – |
| `FORMHP_PF_RELIEF_TELL` | Partner cards are told when nobody hands experts over in a prompt pass, and run it from their recordings | 1 | – | – | 0 | – |
| `FORMHP_PF_RELIEF_WANT_COLD` | Partner cards take over experts from host RAM, too | 1 | – | – | 0 | – |

## Measuring

| Switch | What it does | Code | Flash-Next | Nano 95B | Flash 422B | DeepSeek V4.1 |
|---|---|---|---|---|---|---|
| `FORMHP_ROUND_TALLY` | Every n-th decode round checks itself: each expert of each row has to be computed exactly once, by one card or by the processor. An answer for which that does not hold ends with an error (503, "please ask again"), and nothing of it stays in a cache or on the disk. 1 = every round, 0 = none. It costs nothing that could be measured (well under 0.1 ms a round). The passes of a prompt are all checked, by `FORMHP_PASS_TALLY` | 1 | – | – | – | – |
| `FORMHP_PFLINE` | Time one wide prompt pass in this many step by step | 12 | – | – | – | – |
| `FORMHP_PFGAP_WHERE` | What the scheduler does between two pieces of a prompt | 1 | – | – | – | – |
| `FORMHP_TAILCLOCK` | Time the parts of a round around the layers | 1 | – | – | – | – |
| `FORMHP_PEER_CARDCLOCK` | Time each phase of a prompt piece on the partner cards | 1 | – | – | – | – |
| `FORMHP_SEEN_THERE` | Was a partner card's answer there when the main card looked, or did it have to wait? The kernel says so itself; 0 = guessed from the time, which counted nearly every answer as waited for. The partner cards' prices rest on it | 1 | 0 | – | – | – |

## DeepSeek-V4.1-Flash

These switches are its own:

| Switch | What it does | Default |
|---|---|---|
| `DS41_DRAFT_EXPERTS` | Which of the 128 experts of a drafter's block stay on the card: `99%` = those that hold so much of its picks, counted over the starts before; a number = so many; 0 = all | 99% |
| `FORMHP_PD` | Long prompts run through the lower blocks in wide pieces on the main card alone, where that is faster by the measured times; 0 = never, 2 = whenever a prompt is long enough | 1 |
| `FORMHP_PD_LINE` | Long prompts go through all five cards as a pipeline, every card with blocks of its own, where that is faster by the server's reckoning: 234,000 tokens took 33.8 s to the first token with it and 39.4 s without (EXL3 experts); with those of UD-IQ1_S 226,000 tokens took 25.4 s and 29.3 right after a start, and 234,000 beside seven conversations that were being written (they wait until it is read) 26.5 s and 35.8 after many prompts. 0 = never (and no partner card is made ready for it at the start), 2 = whenever a prompt is long enough for two pieces. Never either where `FORMHP_PREFILL_FIRST=0` lets other answers go on beside a prompt | 1 |
| `FORMHP_PD_CUT` | Which card computes which blocks of the pipeline, as rank:blocks | `0:3 3:1 1:4 0:1 4:1 2:4 0:6` |
| `FORMHP_PD_LINE_ROWS`, `FORMHP_PD_LINE_RING` | Tokens of a piece of the pipeline at the most; experts that are on their way to a partner card at once | 33024, 48 |
| `FORMHP_PD_PLACES` | How many pieces a partner card of the pipeline has room for. Two were slower with EXL3 experts when it was set: 357,503 tokens took 63.3 s where one took 58.1. With the smaller ones of UD-IQ1_S two are faster, 31.4 s against 35.9 for 226,227 tokens when it was set, 25.4 s with two today: `scripts/serve/deepseek-v4.1-flash.sh` sets 2 beside `GGUF_DIR` | 1 |
| `FORMHP_PD_PLACE` | From so many pieces on, a card of the pipeline keeps the experts of its own blocks that lie in host RAM for the length of the prompt, in the rows of the upper blocks' experts; 0 = they come again with every piece | 3 |
| `FORMHP_PD_STAY` | A card of the pipeline keeps the experts of its blocks for the length of a prompt: each comes once, not with every piece, and all ways of sharing out the blocks are reckoned through for every prompt. 0 = they come with every piece | 1 with GGUF experts, 0 with EXL3 ones |
| `FORMHP_PD_STOCK_GIB` | Page-locked host RAM a partner card keeps from the start on for its own experts that make room for the others, GiB at the most: they are back in half a second then and in some 3 from the disk. It goes back when the host has less than 3 GiB left. 0 = none | as many as they take: some 9 for an RTX 3080, 7 for a V100 |
| `FORMHP_LATER_ROWS` | The file of the experts in host RAM has an empty area for every partner card, so that the card can leave the running server: its experts then get their RAM there, and give it back when it returns. The areas take no RAM until then. Read at the start; 0 = none, no card can leave | 1 with DeepSeek-V4.1 and GGUF experts, none elsewhere |
| `FORMHP_CARDS_KEEP_GIB` | So much host RAM stays free when a card leaves the running server, GiB; with less left the card stays and the answer says how much is missing | 8 |
| `FORMHP_PD_GUESTS` | Experts that make room for the pipeline wait in what the main card has free and in the exchange's ring in host RAM; 0 = they are read back from the checkpoint | 1 |
| `FORMHP_PD_SHELF`, `FORMHP_PD_SHELF_LEAVES_GIB` | They wait in host RAM nobody uses, too, where a prompt's pieces ask for them meanwhile (DeepSeek-V4.1's do not); GiB of it that stay free | 1, 0 |
| `DS41_ENGRAM_ROWS` | The Engram rows of a round's tokens are read in one call of C++ by a thread of its own, beside the drafter and beside the round's launch; the 524,288 rows read last stay in RAM (136 MiB). 0 = one by one | 1 |
| `DS41_KV_GROWS` | A conversation's compressed rows and search keys take as much of the main card as it has tokens, 32.5 MiB for 32,768 of them and as much ahead; what the full context would take beyond that, up to 975 MiB, holds experts. 0 = the whole context from the start on, 1,040 MiB | 1 |
| `DS41_ROUND_TOKENS` | Tokens a decode round of one conversation computes at the most: 8, 12 or 16. More than the drafter proposes are the conversation's own text going on; as many are taken as pay by the measured times | 16 |
| `DS41_ROUND_ROWS` | Tokens a decode round computes at the most when several conversations share it: 8, 12, 16, 20 or 24. With 8, four conversations had one draft each. The server takes as many as pay by the measured times | 24 |
| `DS41_ROUND_ROWS_NOW` | The same bound for a running server, in the switch file: at most the rows that were recorded; empty = all of them | (empty) |
| `DS41_SHORT_PIECES` | The norms, the window's rows, the router's choice and the gated unit of a prompt's piece of up to 256 rows in one launch each, where the start timed that quicker: some sixty launches a block less. 0 = torch's launches | 1 |
| `DS41_READ_ROUNDS` | The last tokens of a prompt that is known up to there go through recorded rounds where that is quicker than a pass by the measured times: two new tokens took 190 ms by a pass. 0 = every prompt by a pass, a number above 1 = at the most so many tokens | 1 |
| `DS41_READ_ROWS` | Rows of the widest round recorded for prompts alone, beside those of 32 and 64: 139 new tokens took 320 ms by a pass. Every card records them, the start books what they take. 0 = prompts go through the answers' widths. In the running server: of those the start has recorded, no wider ones | 128 |
| `DS41_HOLD` | The round of the answers that is on its way when a prompt comes is heard to its end, and the scheduler gets its tokens behind the prompt. 0 = it is thrown away and computed again | 1 |
| `DS41_RIDE` | While recorded rounds read a prompt, the answers' next tokens go through the first rows of the same rounds, two or three rounds of them at the most; the prompt is read no more than 25 ms later for it. 0 = the answers wait for the prompt's end | 1 |
| `DS41_KV_LEAVES` | An answer is over and the conversation's rows are in host RAM: its place on the main card goes to the experts at once, and the next question finds its rows there or fetches them while it waits. 0 = it keeps the place until somebody else comes | 1 |
| `DS41_WRITE_READ` | In a round of an answer an update goes into the four streams in one launch with what the next step reads of them; 0 = in two | 1 |
| `DS41_WRITE_WHOLE` | That launch also puts the update together: the routed experts' rows, the shared expert's, and what a request wants taken out of them; 0 = in up to four launches before it | 1 |
| `DS41_RING_ROW` | In a round of an answer a token's K/V row is written straight into the window's ring; 0 = made in one launch and copied in another | 1 |
| `DS41_ROUND_ATTN` | In a round of an answer the attention of a block takes two launches behind its queries where it took eight, sums in 32 bits; 16 = sums in 16 bits; 0 = eight | 1 |
| `DS41_MIX_BESIDE` | In a round of an answer the hyper-connections' coefficients are computed beside the attention and the experts, which do not read them; 0 = in front of them | 1 |
| `DS41_DRAFT_STEP` | The drafter finds each of its tokens in one launch, which reads its table and keeps the largest sum; 0 = in three. The tokens are the same | 1 |
| `DS41_DRAW` | A request with a temperature has its drafts drawn from the drafter's own distribution, and a row takes its draft with min(1, p / q), else says a token out of what is left of p: the text has the same distribution and more drafts stand. For requests that begin; 0 = the likeliest tokens are proposed and compared. A start with 0 has no memory for it | 1 |
| `DS41_TAKE` | The tokens of a round with a temperature are named by seven small launches that read the rows where they stand; without them no draft is drawn. 0 = the server's sampler, every round | 1 |
| `DS41_ONCE_MORE` | While the drafter runs, the host goes once through the steps between its word and the next launch, with last round's numbers, and throws the result away: behind the word they take a third of the time. 0 = not | 1 |
| `DS41_WORDS_BEHIND` | A round that follows another is launched as soon as it is known how many tokens it has; its tokens, places and table rows are laid by a thread of its own while the launch is on its way, and the card waits for them at the round's first gate. 0 = they are copied in front of the launch | 1 |
| `DS41_SAID` | Which of a round's tokens stand, the token behind them and its place are worked out by one launch, for all of a round's conversations. 0 = by torch's twenty | 1 |
| `DS41_DRAFT_SHORT` | 1 = the drafter picks each of its proposals out of a short list, the best token of every 32 by its output matrix alone. Measured: a round of prose lost 0.10 of the 0.74 drafts that stood. 0 = out of the whole vocabulary | 0 |
| `DS41_FEW_ROWS` | A round of one to four tokens has its packed products computed by ExLlamaV3's kernels for few rows, each where it was faster when the server started; 0 = all by the launch the longer rounds have | 1 |
| `DS41_EXL3_ROWS` | A round of 6, 8 or 12 tokens has them computed by a kernel after those, likewise where it was faster; 0 = by the launch the longer rounds have | 1 |
| `DS41_TILES` | Where neither takes a product, the shape of that launch's tiles is the one that was the fastest of ExLlamaV3's when the server started, for the drafter's products as for a round's; 0 = the one its rule of thumb names | 1 |
| `FORMHP_GGUF_WIDE` | A 5090 computes the GGUF experts several rows ask for by launches that load a row's activations 32 bytes at a time and keep them for four rows of a matrix, in rounds of the lengths where they were faster when the server started; 0 = all by the ones before | 1 |
| `FORMHP_GGUF_TILES_ROUNDS` | A recorded round that reads many rows of a prompt has its GGUF experts computed by the kernels a prompt has, an expert unpacked once for up to 64 rows, on each card from the length on where that was faster when the server started; 0 = 32 rows at a time by the launches an answer's rounds have | 1 |
| `DS41_CHOICE` | In a round of an answer the router's choice of experts and the tables the experts' window makes of it come out of one launch, and its products of twelve and sixteen tokens out of one, each where it was faster when the server started; 0 = one behind the other | 1 |
| `FORMHP_GGUF_EXACT_KEPT` | The exact results the start holds the kernels of the GGUF experts against are computed at the first start, 8 s in every process, and kept beside the kernels' libraries; with another torch, kernel, number type or input they are computed again. The cards are asked at every start. 0 = computed at every start | 1 |
| `DS41_SMALL` | In a round of an answer a compressed row and its key are made in two launches, and a search's queries in two, and the router's matrix and the hyper-connections' rows are read once for all tokens; 0 = by some 700 launches of torch a round, and the router and the hyper-connections through Triton | 1 |
| `DS41_ENGRAM_PACKED` | The matrix of the two Engram blocks stands on the main card in six bits, 354 MiB less, and a round multiplies by it in one launch a block. It comes from the GGUF set the experts are in, or is rounded out of the checkpoint's while that is loaded, which is as far off; 0 = the checkpoint's, in 16 bits | 1 |
| `DS41_ENGRAM_TILES` | A round multiplies by that matrix on the tensor cores, up to sixteen tokens in one launch, for every number of tokens where that was faster when the server started; 0 = without them, eight tokens a launch | 1 |
| `DS41_MATRICES_16` | The matrices of the routers, the compression and the search's weights stand on the main card in the checkpoint's 16 bits, 190 MiB less, and are read as they lie; 0 = in 32 | 1 |
| `DS41_TOPK_ROUNDS` | A round picks a token's 512 rows by the kernel the prompts have, wherever that was faster when the server started; 0 = by torch's topk | 1 |
| `DS41_STREAMS` | The hyper-connections of the pipeline's blocks are computed in the 16 bits the streams travel in; 0 = by way of 32 bits | 1 |
| `DS41_CHAT_PIECES` | A conversation is turned into tokens message by message and each message is kept, so that the next turn does it for its new messages only: 7 ms where 117,000 tokens took 188. The tokens are the same. 0 = the whole conversation on every turn | 1 |
| `FORMHP_V100_ARENA_OPEN` | The main card maps the V100s' experts and copies them by itself, as many at once as it wants, if its driver has room for their addresses; else, and with 0, one by one through the V100s' landing areas. Read at the start; by itself with `GGUF_DIR` only | (empty) |
| `FORMHP_V100_LANE_GIVES_WAY` | A V100 goes on with its rounds while it loads experts; only a change of the expert table waits, for the one expert on its way. 0 = every round waits until all its loads are under way | 1 |
| `FORMHP_TEXT_REPEAT` | Where the end of a conversation has stood in it before, what followed then is proposed beside the drafter's tokens; 0 = the drafter's alone | 1 |
| `FORMHP_TEXT_ALIKE` | How sure each of those tokens is follows from whether the other places with the same end go on with it, too: a round ends in front of a record's number; 0 = one rate for the whole copy | 1 |
| `DS41_DRAFT_AT_ONCE` | One launch of the drafter for up to four conversations of a round, two for five to eight. 0 = for two at the most. The start looks whether both say the same; also in the switch file | 1 |
| `DS41_ROUND_AB` | For measuring: every length of a round is recorded a second time with the shared expert as `DS41_SHARED_EARLY=0` has it, 450 MiB of the main card; `ML5_WINDOW_FORK_ARM=0` in the switch file replays that set | 0 |
| `DS41_SHARED_EARLY` | In a round of an answer a block's shared expert runs beside the router and the request to the other cards; 0 = behind them, beside the card's own experts, which end that much later | 1 |
| `FORMHP_PD_HELP` | The two RTX 3080 compute the experts they hold for these pieces. Measured slower: 100,962 tokens took 22.4 s with it and 20.8 s without | 0 |

And this is what its start script sets beside the column above. Half of its experts lie in host RAM, 11 MB each, so most of it is about memory:

| Switch | What it does | Code | Start script |
|---|---|---|---|
| `FORMHP_PROMPT_ROWS` | The widest piece of a long prompt; where the card has less room the server takes narrower ones. Not set = the scheduler's own size | (empty) | 16384 |
| `FORMHP_COLD_STREAM_ALL_FRAC` | From which share of its experts on a layer of a prompt gets all of them brought ahead, until the server has learned it | 0.5 | 0.7 |
| `FORMHP_PASS_POST_MIB` | At least so much memory of the main card is planned for a prompt pass; a decode lends it to experts | (empty) | 4200 |
| `FORMHP_CHUNK_CACHE_TRIM_HEADROOM_MIB` | How close to its hard limit the main card gives unused blocks back to the driver | 512.0 | 128 |
| `FORMHP_COLD_STREAM_RING` | Places for experts a prompt brings to the main card | 256 | 96 |
| `FORMHP_COLD_STREAM_RING_DEEP` | ... for a wide piece | 384 | 96 |
| `FORMHP_PARTNER_LEND_RING` | The same on an RTX 3080 and on a V100, in expert rows a decode uses; empty = by the plan | (empty) | peer:36,v100:16 |
| `FORMHP_V100_STATION_PLACES` | How many experts of the other cards a V100 has room for on their way through it, 10.7 MiB each. With four the main card stood up to 6 s in a prompt of 357,000 tokens for nothing but these | 4, with Flash-Next 8 | 8 |
| `FORMHP_PEER_SIDE_MIB` | What the plan books beside the experts of a partner card, more or less than its own figure | (empty) | peer:0,v100:-640 |
| `FORMHP_PF_XCHG_DEPTH` | Pieces of a pass on their way between the cards at a time | 4 | 2 |
| `FORMHP_PFCARD_SMALL_ROWS` | Up to so many rows a pass is timed on the card layer by layer | 1024 | 8192 |
| `FORMHP_PEER_PFGRAPH` | Partner cards replay recorded graphs in a prompt pass | 1 | 0 |
| `FORMHP_PF_RELIEF` | Partner cards behind a slow link give experts away in a prompt pass | (empty) | off |
| `FORMHP_HEAT_RING` | Every round's use of the experts is heard, also while the host is a round ahead | 0 | 1 |
| `FORMHP_LEND_HEIGHT_STAND_S` | Seconds a height of the lent memory stands before it is changed; 0 = no such rule | 20 | 0 |
| `FORMHP_ZC` | RTX cards compute experts in host RAM where they lie | 1 | 0 |
| `FORMHP_ZC_ZMAX` | ... at most so many a layer | 16 | 8 |
| `FORMHP_CPU_STORE_DIR` | Folder for the experts in a form of the processor's own; off = it computes the checkpoint's rows | /var/lib/htsglang/formhp-cpu-store | off |
| `FORMHP_CPU_HUGEPAGES` | Pages of 2 MiB for them | 1 | 0 |
| `WEIGHT_LOADER_PREAD` | What is no routed expert is read by calls to the disk, not page by page through a memory map | 0 | 1 |
| `WEIGHT_LOADER_PREAD_STREAM` | ... tensor by tensor and at most 1 GiB ahead, by eight readers; 0 = a file at a time | (empty) | 1 |
| `WEIGHT_LOADER_COALESCE_MIB` | ... what lies side by side in the files in one piece of up to so many MiB; 0 = each tensor by itself | 0 | 16 |
| `FORMHP_COLD_PIN_V100` | The V100s register the experts in host RAM with their driver, 1.3 GB of the kernel's memory each. With `GGUF_DIR` they do: 35 GiB instead of 90 | 1 | 0 |
| `FORMHP_COLD_PAGED_GIB` | So many GiB of the least used experts are registered with no card | 0 | 6 |
| `FORMHP_FORMSTORE_HOST_MARLIN_MIB` | Page-locked memory for experts on their way between host and cards; empty = by need | (empty) | 680 |
| `FORMHP_SWAP_SLOTS` | Places of the older exchange's mailbox in host RAM; 0 = by the plan | 0 | 2 |
| `BARLINK_HOST_SLOT_MIB` | A rank's slot for collectives over host RAM; empty = as between the cards | (empty) | 4 |
| `FORMHP_DRAFTER` | Which drafter runs | dflash2 | mtp |
| `FORMHP_VISION` | Images; lease = their encoder is on the card while it computes one, off = refused | (empty) | lease |

## Next to be measured

These rules are newer than the last measurements of some of the models. A new rule is on by default. Here it is
off only until somebody has run it. This is what is missing.

The Flash 422B already runs with most of its rules in this list: those it took over (see the top of the page), and
`FORMHP_PARTNER_LEND`, which its start script turns on. For these its column says how to measure each one by itself.

| Switch | Flash-Next | Nano 95B | Flash 422B |
|---|---|---|---|
| `FORMHP_EDIT_READERS` | Nothing: it is on | Nothing: it is on | The same, and right answers: its exchange also writes rows in host RAM |
| `FORMHP_TWINS` | Nothing: it is on under another name, its start names a group (`PDFLIP_D_TWIN_PASS`) | Nothing: it is on | The same with its two sessions |
| `FORMHP_FRONT_QUICK` | Nothing: it is on | Nothing: it is on | The same |
| `FORMHP_SCHED_CORE_LEAVE` | Nothing: it is on | Nothing: it is on | The same with its two sessions |
| `FORMHP_LIVE_AUDIT_SLICE` | Nothing: it is on | Nothing: it is on | The same |
| `FORMHP_PF_RANGES_PROBE_EVERY` | Nothing: it is on. No pass tries three ranges any more, they were never faster | Nothing: it is on | The same |
| `FORMHP_PEER_COLD_PASS` | Nothing: it is on | Nothing: it is on | The same, while no expert lies in host RAM |
| `FORMHP_LAND_BOOK_ASK` | Nothing: it is on | Nothing: it is on | The same |
| `FORMHP_V100_BYTES_S` | It is on, at 60: its experts change their form on the way to and from a V100. A start whose log line `FORMHP-V100-HOLDS` says "0 differ" while a round takes as long as before; then 7200 | Nothing: it is on, and without effect as long as this model runs without V100s | The same |
| `FORMHP_FIRST_TOKEN_AT_ONCE` | Nothing: it is on | Nothing: it is on | Twenty short questions one after the other, on / off / on / off: time to the first token, right answers |
| `FORMHP_PREPARE_NOSYNC` | Nothing: it is on | Nothing: it is on | The same prompt: the pause between two pieces |
| `FORMHP_SOFT_LINE` | Nothing: it is on | Nothing: it is on. 220,745 tokens took 0.7 to 1.2 seconds less, 141,633 as long as before | A prompt of 200,000 tokens and twenty follow-up questions, off / on / off: the width of the passes (`soft-line` in the log lines `FORMHP-CHUNK-FIT`), the least free memory of the main card |
| `FORMHP_PEER_ROOM_HARD_LINE` | Nothing: it is on | Nothing: it is on, measured together with the line above | The same prompt, off / on / off: the width of its pieces, how much room each partner card is asked for and gives, its least free memory |
| `FORMHP_TOOK_PRICE` | Nothing: it is on | Follow-up questions with 100 to 4,000 new tokens. The log lines `FORMHP-TOOK-PRICE` say what each pass took, also while it is off; none may take more than its price | The same, and a prompt of 30,000 tokens: with 4,096 rows its passes are priced this way, too |
| `FORMHP_PF_OVERLAP_MIN_RANGE_ROWS` | A prompt with 3,100 to 4,000 new tokens: the time of its pass | Nothing: it is on | Nothing: it is on. 293,812 tokens took 209 seconds instead of 294 |
| `FORMHP_CHUNK_SERIES_WIDTH` | A prompt of 200,000 tokens: the width of its pieces and the least free memory of the main card | The same | Nothing: it is on. Pieces no longer fall from 3,816 rows to 106 when the price stands at the edge |
| `FORMHP_STAGED_KEEP` | A prompt of 60,000 tokens, off / on / off: `pending_last` in the log lines `FORMHP-PF-LAYERMEM`, the time of a pass, right answers | Nothing: it is on, and without effect as long as this model runs without V100s | Nothing: it is on. A pass of 3,520 rows needs 270 MiB less |
| `FORMHP_LEND_PAUSE` | No effect: it lends no rows this way | Nothing: it is on, and has not run with this model yet. The same questions as for the 422B | Ten questions of 1,000 to 5,000 new tokens in one conversation, off / on / off: the time to the first token, the log lines `FORMHP-LEND-ROWS GIVE-BACK` (in front of a pass, or "nobody writes") |
| `FORMHP_LEND_ROWS_REST` | No effect: it lends no rows this way | Nothing: it is on | Ten minutes of decoding and a prompt of 200,000 tokens, on / off / on: how many levels of experts are lent (the log line `FORMHP-LEND-ROWS REST` names both figures), the least free memory of the main card |
| `FORMHP_CHUNK_WHOLE_REST` | Prompts a little longer than one pass: how many passes they take, the least free memory of the main card | The same | Nothing: it is on |
| `FORMHP_PF_LEVEL` | Follow-up questions with 100 to 1,000 new tokens while experts lie in host RAM, on / off / on: the time of the pass, right answers | Nothing: it is on, and without effect as long as all its experts lie in the cards' memory | Nothing: it is on |
| `FORMHP_COPY_GATE` | A prompt of 200,000 tokens whose passes stream experts, on / off / on: the time of a pass, right answers. The log line `FORMHP-COPY-GATE` names the way it takes | Nothing: it is on, and without effect as long as all its experts lie in the cards' memory | Nothing: it is on |
| `FORMHP_HEAT_FEED_EVERY` | Some minutes of decoding with a repetition penalty: the exchanges a minute, the time per round | Measured, 0 stays: with 8 a round takes 8.05 ms instead of 7.71 with one session and 19.33 instead of 18.86 with eight, and twice as many experts move | Nothing: it is on |
| `FORMHP_PEER_RING_AIR_MIB` | A prompt of 60,000 tokens while experts lie in host RAM, with 624, 100 and 624 again: how many experts each partner card loads, its least free memory, the time per pass | The same | Nothing: it is on |
| `FORMHP_STAY_RESIDENT` (start) | A start with it on, on a host short of RAM: the time to the first token of a question behind a pause of some minutes, and the RAM the front holds | Nothing: it is on | Nothing: it is on |
| `FORMHP_SHORT_REST` | Nothing: it is on | Nothing: it is on | Follow-up questions with up to 128 new tokens, alone and beside a running answer: `fit_ms` in the log lines `FORMHP-PFGAP`, the least free memory of the main card |
| `FORMHP_SAME_AGAIN` | Nothing: it is on | Nothing: it is on | A prompt of 200 000 tokens off / on / off in the switch file: `fit_ms` and `room_ms` in the log lines `FORMHP-PFGAP`, the same widths, the least free memory of the main card, the time of the prompt |
| `FORMHP_ROOM_VA` | Prompts of 1,500 to 72,000 tokens, three ways in one run, turned in the switch file while nothing runs: this 0, this 1 with `FORMHP_ROOM_VA_NEED` 0, both 1. `room_ms` in the log lines `FORMHP-PFGAP`, the time until the room is back, the same widths, the least free memory of the main card. With all sessions: `pages_missing` in the line of the grow | The same | The same |
| `FORMHP_ROOM_VA_NEED` | The same run | The same run | The same run |
| `FORMHP_STAGE_WHEN_USED` | A start with it on: the log must not say `booked from here on`. Least free memory of the main card beside a prompt of 200,000 tokens | The same | The log says `booked from here on` once, soon after the start |
| `FORMHP_WEIGHTS_OWN_POOL` (start) | Nothing: it is on, but acts only on a server without a memory saver, and this one has one | A start with 0: the log says how much went back (`of empty blocks back to the driver`) and how many experts the plan puts on the main card. Least free memory of that card beside a prompt of 200,000 tokens | Nothing: it is on |
| `ML5_EXPERTS_PREFILL_KERNEL` | No effect: another expert kernel | Its card probe. Then prompts of 60,000 and 200,000 tokens with `auto` and `marlin` in turn: the time of the whole prompt, as the kernel draws more power | No effect: another expert format |
| `FORMHP_FILL_KEEP` | Nothing: it is on | Prompts one right behind the other with its two sessions, off / on / off in the switch file: the first token of 3 000 and 5 900 tokens comes earlier, right answers, also beside a decode. (On the Qwen a quarter of what was copied stayed; what it gained is that a prompt no longer went in two passes.) | The same |
| `FORMHP_SEND_WINDOW` | Nothing: it is on | Nothing: it is on | Questions of 100 to 1,000 new tokens and a prompt of 200,000: time per pass, right answers |
| `FORMHP_STAGED_FLAG_CALLBACK` | A prompt of 60,000 tokens with the V100s in, off / on / off: the log line `FORMHP-STAGED-WORD on`, the time of a pass, right answers | The same, once it has its V100s | The same |
| `FORMHP_STAGED_ROWS_DIRECT` | The same run | The same run | The same run |
| `FORMHP_PF_OVERLAP_LOGPROB` | Nothing: it is on | Nothing: it is on | Prompts of 14,000 and 33,000 tokens whose probabilities are asked for, with 1 in the switch file: `mode=wavefront` in the log lines `FORMHP-PFOVERLAP`, the same probabilities, no line `PASS-POST EXCEEDED` |
| `MAMBA_SLOT_ZERO_FILL` | Nothing: it is on | Nothing: it is on | The same |
| `FORMHP_PEER_LINK_PROBE` (start) | Nothing: it is on | Nothing: it is on, and without effect as long as this model runs without V100s | The log lines `FORMHP-PEER-LINK rank 3` and `rank 4` must show the rates of a copy test, the plan's line `FORMHP-CLASS-COST` the prices at them |
| `FORMHP_SEEN_THERE` | Some minutes of decoding with 1 and 8 sessions, off / on / off: `rtt_waited_share` in the log lines `FORMHP-GRAPHCLOCK` falls well below 1.00, a round takes as long as before. Then a start that plans with the new prices: time per round | Nothing: it is on | The same with its two sessions |
| `FORMHP_CLASS_COST_STARTS` | Two starts in a row with it on: the plan's line `FORMHP-CLASS-COST` says `slope over n starts`, and the split of the experts between the two V100s stays about the same | Nothing: it is on, and without effect as long as this model runs without V100s | The same as Qwen |
| `FORMHP_MTP_RING_CELLS` (start) | Nothing: it is on, and its MTP head has these cells already | Nothing: it is on | The same with its two sessions |
| `ML5_LN_FUSED` (start) | Nothing: it is on, but acts only on the Mistral models | Nothing: it is on | The same with its two sessions |
| `FORMHP_KVS_MANY` (start) | Nothing: it is on | Nothing: it is on | The same with its two sessions |
| `FORMHP_TAIL_QUICK` | Nothing: it is on | Nothing: it is on | The same with its two sessions |
| `FORMHP_DOOR_EARLY` | Nothing: it is on | Nothing: it is on | The same with its two sessions |
| `FORMHP_ZC_BESIDE` (start) | A start with it on: the log says `FORMHP-ZC-BESIDE ON`, `host_zc_ms` in the log lines `FORMHP-GRAPHCLOCK` falls to about nothing. Time per round, right answers beside a long prompt that pushes experts into host RAM | Nothing: it is on, and without effect as long as all its experts lie in the cards' memory | No effect: its model has no shared expert to add them to |
| `FORMHP_RAM_SHARE` | It works only where the main card reads no experts from host RAM itself (`FORMHP_ZC=0`): a start like that with it on (the switch file turns it off and on again there, a start with 0 it does not turn on): right answers, time per round, how many experts a layer each partner card takes | Nothing: it is on, and without effect as long as all its experts lie in the cards' memory | Nothing: it is on |
| `FORMHP_PARTNER_LEND` (start) | A start with it on and experts in host RAM: a wide prompt after the first give-back keeps the width of its passes, right answers | Nothing: it is on, and without effect as long as all its experts lie in the cards' memory | A start with it on: a wide prompt after the first give-back keeps the width of its passes; then ten minutes of decoding and prompts, the partner cards' least free memory |
| `FORMHP_GRAMMAR_OVERLAP` | Twenty answers held to a JSON schema and some forced tool calls, alone and with all seats taken, on, off, on and off in the switch file: the time of a round, every answer valid, the same ones without a temperature | Nothing: it is on | Nothing: it is on |
| `FORMHP_CXXLOOP_GRAMMAR` | The same answers with `FORMHP_GRAMMAR_OVERLAP` on and this on, off, on and off: the time of a round, and `dflash_mask_rounds=` in the line `FORMHP-CXXLOOP stage=tail` above 0 | Nothing: it is on | Nothing: it is on |
| `FORMHP_SHORT_READ` | A start with `FORMHP_WIDE_ROUND` on. With two sessions in place and more than 131,072 tokens behind it: the same answers as from a pass, no log line `FORMHP-KVSTREAM OVERFLOW`. Then the time to the first token, off / on / off (with one session a turn took 785 ms instead of 878) | Nothing: it is on | The same with its two sessions |
| `FORMHP_KV_FEW_PIECES` | A start with it on and half an hour of agents' work: how many wide passes deeper than 40,000 tokens did not get their K/V ahead (56 % without it) | No effect: its pool has no pages | No effect: the same |
| `FORMHP_RAM_FAR` | Experts in host RAM, then ten minutes of decoding, off / on / off in the switch file: the log line `FORMHP-RAM-FAR ON` (without it every row is registered, and the rule changes nothing), time per round, right answers | Nothing: it is on | Nothing: it is on |
| `FORMHP_FLAG_VIEW` | Nothing: it is on, each card proves it at the boot | Nothing: it is on | The same |
| `QSA_TOPK_SAMPLE_FROM` | Nothing: it is on | Nothing: it is on | The same |
| `FORMHP_PF_RELIEF_HALVES` | Nothing: it is on. It shows from a start with `FORMHP_PF_RELIEF_PEER_SLOTS=96` | Nothing: it is on, and without effect as long as this model runs without V100s | The same |
| `FORMHP_PF_RELIEF_TELL` | Nothing: it is on | Nothing: it is on, and without effect as long as this model runs without V100s | The same |
| `FORMHP_SEATPUT_BLOCKS` | Its card probe. Then a prompt of 30,000 tokens with `auto`, 0 and `auto` again: the time per piece, right answers | The same | The same |
| `FORMHP_PF_OWN` | A prompt of 200,000 tokens with `auto`, 0 and `auto` again: the time per piece. The log line `FORMHP-PF-OWN` says what each number of experts took | The same | The same |
| `FORMHP_PF_RELIEF_COLD_FROM` | Questions of 200 to 3,000 new tokens while some hundred experts lie in host RAM, with 128, 0 and 128 again: the time of the pass, `cold_given=` in the log line `FORMHP-PFOVERLAP`, right answers | Nothing: it is on, and without effect as long as this model runs without V100s | No effect: its record ring is too small for it |
| `FORMHP_KV_RESERVE_RELEASE_SHARE` | Nothing: it is on | Nothing: it is on | The same |

All but those marked `(start)` can be turned while the server runs; for these it takes two starts. Once a rule has passed, delete its line in the module, its value
in the tables above and its line here.

## On for every model, not yet run with each

These rules came from one model and are on for all of them, DeepSeek-V4.1-Flash too. The table says with which of the other three they have run on
the cards.

| Switch | What it does | Flash-Next | Nano 95B | Flash 422B |
|---|---|---|---|---|
| `FORMHP_ARRIVED` | A 3080 checks that every byte of a decode request has arrived, waits for what has not and counts it; 0 = it goes by the request's flag alone | not yet | ran | not yet |
| `FORMHP_LOAD_TURNS` | The experts a partner card gets while the server decodes go into its copy queue one behind the other, so that its next round begins on time; 0 = all of a step at once | not yet | not yet | not yet |
| `FORMHP_BRANCH_SMALL_PAGE` | A prompt that branches off a cached one also keeps the states at its end and at its last message; 0 = off | no effect | ran | not yet |
| `FORMHP_PASS_END` | The bookkeeping behind the last answer of a prompt pass is done while the cards still compute; 0 = afterwards, the cards wait | not yet | not yet | not yet |
| `FORMHP_PF_OVERLAP_TRACK_LISTS` | A prompt pass takes the lengths of the saved states from the scheduler, not from the card; 0 = off | ran | ran | not yet |
| `FORMHP_PROBE_HEAT` | Health checks and pings do not count as use when experts are placed; 1 = they count | ran | ran | not yet |
| `HEALTH_GENERATE_EVERY_S` | `/health` generates a token only if nothing was heard for 300 seconds; 0 = every time | ran | ran | not yet |
| `FORMHP_GC_QUIET` | Python's garbage collector runs its long pass when nobody waits; 0 = whenever it likes | not yet | ran | not yet |
| `FORMHP_NARROW_RESCUE` | A pass of fewer than 64 tokens beside unused pass memory gives that memory back and is sized once more; 0 = it runs as it is | not yet | not yet | not yet |
| `FORMHP_PRICE_LEAST` | However little the first prompts of a start took, a prompt pass is let in only where the dearest of its size in earlier starts would fit, with the memory that stays free beside every pass counted in; 0 = what this server's own passes took decides alone | not yet | not yet | no effect |
| `FORMHP_TABLE_ROUND` | Every change of the expert table names the round from which it holds, and every card answers from which round it had it; a difference is an error line. 0 = not compared | ran | ran | not yet |
| `FORMHP_V100_FRESH_ASK` | Behind a pause a V100 is asked for its free memory before the first pass; 0 = that pass has one page | ran | no effect | not yet |
| `FORMHP_V100_WINDOWS` | The rows a V100's experts compute with and their results go from card to card in both directions; 0 = through host RAM | not yet | no effect | not yet |
| `FORMHP_SHORT_WINDOWS` | The memory a 3080 keeps for the rows it is sent ends where it is used, the rest holds experts; 0 = it is as long as the main card's | no effect | not yet | not yet |
| `FORMHP_STREAM_LEARN` | How a prompt pass gets its experts from host RAM is chosen by the times earlier passes took, those before a restart too, and nothing is tried out twice; 0 = anew at every start | not yet | not yet | not yet |
| `FORMHP_PFHYB_RANGES` | The processor computes its part of a prompt window range by range; the first range goes on as soon as its own rows are complete; 0 = it waits for the processor's part of the whole window | no effect | no effect | not yet |
| `FORMHP_PFHYB_FIRST` | The first piece of a long prompt loads ahead as many experts as the cards can hold for it, as nobody knows yet which ones it needs; 0 = by what earlier requests used | no effect | no effect | not yet |
| `FORMHP_TIER_CALL_ROWS` | The main card computes a prompt window's experts in one call for all its rows, up to so many (8,192), where the experts are EXL3; 0 = a call for every 2,048 rows | no effect | no effect | not yet |
| `FORMHP_CPU_BIG_PIECES` | The processor's share of a prompt: its threads take large pieces of the EXL3 experts first and small ones last, so an expert's input is prepared once; 0 = for every 128 rows of its output | no effect | no effect | not yet |
| `FORMHP_CPU_ALONG_INPUT` | An EXL3 expert the processor computes in a decode round is shared among its threads along the input: each prepares its own part, once, and they end together; 0 = in blocks of 128 output rows | no effect | no effect | not yet |
| `EXL3_MOE_TILES` | Experts with many rows in a prompt window are computed in kernel tiles of 32 or 64 rows, where they are EXL3; 0 = 16 for all | no effect | no effect | not yet |
| `FORMHP_HEAT_ORDER` | An expert on a slower card that is asked for more than one on a faster card changes places with it, also on the V100s, which exchanged with host RAM alone; 0 = as before | no effect | no effect | not yet |
| `FORMHP_HEAT_DIRECT` | A V100 and a 3080 do so straight from card to card; 0 = through host RAM, at most two a round, and no card writes into another one's rows or goes through a V100's landing area any more; what is under way arrives | ran | no effect | not yet |
| `FORMHP_CARD_PATHS` | Experts change places from card to card: the two RTX 3080 with every model, all cards where there are V100s; each pair is proven at the start, one that is not is named with its reason. 0 = through host RAM; the main card and the RTX 3080 stay direct | ran | not yet | not yet |
| `FORMHP_V100_DIRECT` | A V100 opens a few experts' room to the other cards (8 with Flash-Next: 22 MiB on each V100 and 24 more to change their form in; 4 with Flash 422B: 44 MiB; booked in the plan), where an expert changes places, and his form where the V100's is another one; the V100s open their memory to each other. 0 = through host RAM | ran | no effect | not yet |
| `FORMHP_CARD_PUSH` | A V100 writes experts straight into a 3080's memory, each pair of cards proven at the start; 0 = through host RAM (read at the start) | no effect | no effect | not yet |
| `FORMHP_LENT_HEAT` | Experts in the main card's lent memory give way to busier ones like any others; 0 = they stay until a prompt takes the memory back | no effect | no effect | not yet |
| `FORMHP_XCHG_ROUND_REST` | The exchange of experts beside a decode round ends as much earlier than the round as the host needs for what it does behind it; 0 = it ends when the round is over | no effect | not yet | not yet |
| `FORMHP_PROMPT_FIRST` | While a prompt takes lent memory back, no new exchange of experts is looked for; 0 = it is | no effect | not yet | not yet |
| `FORMHP_PROMPTS_BESIDE` | The exchange of experts goes on beside what a prompt runs: beside its recorded rounds as beside an answer's, in one step in front of a pass, and behind an answer until somebody asks; a scan orders as much as fits beside what runs. 0 = in front of a prompt it takes as many steps as it finds something to do, while no card computes | not yet | not yet | not yet |
| `FORMHP_VMM_BACK_RUNS` | What the lent experts of the main card gave back goes to the driver a run of pages at a time, in front of the prompt that waits for it; 0 = page by page | not yet | not yet | not yet |
| `FORMHP_RAM_ONE_JOB` | What the exchange of experts copies between the main card and host RAM goes out as one job of its engine a scan and direction; 0 = a task of the copy thread for every expert | not yet | no effect | not yet |
| `FORMHP_ROWS_FIRST` | The exchange of experts looks for a free row before it goes through a layer's experts in host RAM; 0 = afterwards | not yet | no effect | ran |
| `BARLINK_TURNS` | One process at a time registers another card's memory, where the driver takes long for it: two V100s together were half as fast as one alone; 0 = all at once (read at the start) | not yet | not yet | not yet |
| `FORMHP_HEAT_AHEAD_TWICE` | In a pass of 1,025 to 4,000 tokens up to twice as many experts of host RAM are brought ahead for the next layer; 0 = as many as in a shorter one | no effect | no effect | not yet |
| `FORMHP_PENALTY` | The main card counts for the frequency, presence and repetition penalties, `min_new_tokens` and the biases of a request: each token of a round sees the ones before it, and these answers are as quick as others. 0 = the processor counts once a round, for requests that begin afterwards; a server that was started with 0 needs a start for 1 | not yet | not yet | not yet |
| `FORMHP_PENALTY_DRAFT` | The MTP head proposes what the penalties leave; 0 = it proposes without them, and more of its proposals are refused | no effect | not yet | not yet |
| `FORMHP_CXXWARM_PENALTY` (start) | The start records the rounds of requests with penalties too; 0 = the first such requests do | not yet | not yet | not yet |
| `FORMHP_XCHG_ROUND_END` | The exchange of experts beside a decode round ends with the round and goes on beside the next one; 0 = the card waits until every expert that was to move has set out | no effect | not yet | ran |
| `FORMHP_TIER_BEFORE_BARRIER` | A V100 reads its experts and checks its kernels while the other cards still load; 0 = when they are done, and all of them wait for it (read at the start) | not yet | no effect | not yet |
| `RANK_TEMPLATE_AHEAD` | The interpreter the V100s' processes are forked from starts with the server's first step, not when it has read its arguments: it needs longest of all. 0 = then (read at the start) | not yet | no effect | not yet |
