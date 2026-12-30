"""pd-v100 (21.12.2026): the planner of the V100 prefill group (formhp_pdv100_plan).

The planner's contract (P = both V100 while D decodes, the rotating part of the weights pinned and streamed, variant S, the
experts' host store in the cards' TurboMind form; F1: D takes over only when the MEASURED rest is shorter there):

* the block kinds are the config's (pinned against configs/mistral_large_5.parse_hybrid_layer_pattern);
* BOOT: each card's fixed blocks are contiguous at the outer end of its side, within its room next to the longest job's index; the rest is
  the host store, its bytes the sum of the rotating blocks;
* a STAGE costs max(compute, ingress) (copies overlap compute), the hand-off rows load the SECOND stage's link, the embedding rows the first's,
  every streamed MoE block its repack (0 for the TM store), every SDSA layer its K/V picks (variant S);
* the JOB plan is the brute-force minimum over split and chunk size; a slow link gets fewer streamed blocks; spare room keeps blocks resident
  (streamed once); a short prompt's floor is both stages one after the other with the second prefetching;
* the HAND-OFF follows F1 and never happens without a measured D rate;
* a missing rate is a named refusal, never a default.
Mutants: the sum instead of the max, the hand-off rows on the first stage, the F1 comparison turned round -- each caught.
"""

from __future__ import annotations

import dataclasses

import pytest

from flliper.srt import formhp_pdv100_plan as P
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
MIB = 1 << 20
TM_EXPERT = 3932160
#: compact bytes of a block in the TM store (experts 512 x TM + dense MXFP8 of the kind; blockbytes.py of the plan)
BYTES = {P.KIND_GDP_MOE: 512 * TM_EXPERT + 92 * MIB, P.KIND_ATTN_MOE: 512 * TM_EXPERT + 60 * MIB, P.KIND_GDP_NONE: 61 * MIB,
         P.KIND_GDP_DENSE: 135 * MIB}
GEO = P.Geometry(stream_bytes=3 * 3072 * 2, embed_bytes=3072 * 2, kv_bytes=2 * 272, index_bytes=132, topk=2048)


def card(name: str, h2d: float, room: float, scale: float = 1.0, kv: float = 0.0) -> P.CardRates:
    us = {P.KIND_GDP_MOE: {300: 40.0 * scale, 32768: 6.5 * scale}, P.KIND_ATTN_MOE: {300: 35.0 * scale, 32768: 5.0 * scale},
          P.KIND_GDP_NONE: {300: 12.0 * scale, 32768: 2.4 * scale}, P.KIND_GDP_DENSE: {300: 20.0 * scale, 32768: 4.6 * scale}}
    return P.CardRates(name=name, h2d_gbs=h2d, us_per_token=us, idx_us_per_row={131072: 2.2 * scale, 1048576: 17.6 * scale},
                       attn_us_per_row=0.8 * scale, convert_ms_per_block=0.0, kv_gather_gbs=kv or h2d * 0.6, room_mib=room)


#: room = NVML free - the card's posts of the plan's table (context 700, floor 400, GDP states 45, streams 1152 / 1728, work 1100, K/V stage
#: 544, dense unpack 110, two TM slots 2 x 2012) -- the index of the longest job is the planner's own term
CARDS = {"v100a": card("v100a", 11.1, 8069.0), "v100b": card("v100b", 3.3, 7493.0)}
BLOCKS = P.blocks_from(PATTERN, BYTES)


def test_pattern_matches_config_parser():
    from flliper.srt.configs.mistral_large_5 import parse_hybrid_layer_pattern

    want = [f"{b.mixer}+{b.ffn}" for b in parse_hybrid_layer_pattern(PATTERN)]
    got = P.kinds_from_pattern(PATTERN)
    assert got == want
    assert len(got) == 40
    assert got.count(P.KIND_GDP_MOE) == 20 and got.count(P.KIND_ATTN_MOE) == 8
    assert got.count(P.KIND_GDP_NONE) == 8 and got.count(P.KIND_GDP_DENSE) == 4
    with pytest.raises(P.PlanError):
        P.kinds_from_pattern("M-E")              # a second FFN for one block is no pattern


def _check_boot(boot_fn):
    boot = boot_fn(BLOCKS, CARDS, ("v100a", "v100b"), GEO, 1 << 20)
    fa, fb = boot.fixed["v100a"], boot.fixed["v100b"]
    assert fa and fa == tuple(range(len(fa))), "the first card's fixed blocks are the prefix"
    assert fb and fb == tuple(range(40 - len(fb), 40)), "the second card's fixed blocks are the suffix"
    assert not set(fa) & set(fb)
    for name, fx in (("v100a", fa), ("v100b", fb)):
        room = CARDS[name].room_mib * MIB - 8 * GEO.index_bytes * (1 << 20)
        assert sum(BLOCKS[i].nbytes for i in fx) <= room
        nxt = len(fx) if name == "v100a" else 39 - len(fx)
        assert sum(BLOCKS[i].nbytes for i in fx) + BLOCKS[nxt].nbytes > room, "as many as fit: the next block would not"
    assert set(boot.rotating) == set(range(40)) - set(fa) - set(fb)
    assert boot.host_bytes == sum(BLOCKS[i].nbytes for i in boot.rotating)
    assert "PDV100-PLAN boot" in boot.line
    return boot


def test_boot_fixed_ends_and_host_bytes():
    boot = _check_boot(P.boot_plan)
    # the Mistral numbers of the plan: 3 + 3 MoE blocks fixed, ~43 GiB rotating in the TM form
    assert sum(1 for i in boot.fixed["v100a"] if BLOCKS[i].moe) == 3
    assert sum(1 for i in boot.fixed["v100b"] if BLOCKS[i].moe) == 3
    assert 42.5 < boot.host_bytes / 2**30 < 44.0


def test_boot_refuses_a_bad_order():
    with pytest.raises(P.PlanError):
        P.boot_plan(BLOCKS, CARDS, ("v100a", "v100a"), GEO, 1 << 20)


def _check_stage(cost_fn):
    a, b = CARDS["v100a"], CARDS["v100b"]
    ids = [4, 5, 6, 7]                             # gdp+moe, gdp+moe, gdp+none, attn+moe
    c1 = cost_fn(b, BLOCKS, ids, [4, 7], 32768, 131072.0, True, GEO)
    c2 = cost_fn(b, BLOCKS, ids, [4, 7], 32768, 131072.0, False, GEO)
    # the stage's time is its two-slot timeline: never below the serial compute nor the weight bytes the copy engine moves
    assert c1.ms == c1.sim_ms and c1.sim_ms >= c1.compute_ms - 1e-9
    assert c1.sim_ms >= sum(BLOCKS[i].wire_bytes for i in [4, 7]) / (b.h2d_gbs * 1e6) - 1e-9
    # the second stage receives the hand-off rows, the first the embedding rows: only the ingress differs, by exactly their bytes
    d = (GEO.stream_bytes - GEO.embed_bytes) * 32768 / (b.h2d_gbs * 1e6)
    assert c2.ingress_ms - c1.ingress_ms == pytest.approx(d, rel=1e-9)
    assert c2.compute_ms == pytest.approx(c1.compute_ms)
    # streaming more blocks costs ingress, not compute (the TM store needs no repack)
    c3 = cost_fn(b, BLOCKS, ids, [4, 5, 7], 32768, 131072.0, True, GEO)
    assert c3.ingress_ms - c1.ingress_ms == pytest.approx(BLOCKS[5].nbytes / (b.h2d_gbs * 1e6), rel=1e-9)
    assert c3.compute_ms == pytest.approx(c1.compute_ms)
    # variant S: the SDSA layer pays its picks on the link and in its gather time
    assert c1.parts["kv_mib"] == pytest.approx(min(131072 + 32768, 32768 * 2048) * GEO.kv_bytes / MIB)
    assert c1.ms > 0 and c1.bound in ("stream", "compute")
    del a


def test_stage_cost_rules():
    _check_stage(P.stage_cost)


def _brute(tokens, prefix, boot, rows_choices, room=None):
    a, b = boot.order
    fa, fb = boot.fixed[a], boot.fixed[b]
    best = None
    for k in range(max(fa) + 1, min(fb) + 1):
        for rows in rows_choices:
            t = min(rows, tokens)
            n = -(-tokens // t)
            plan = P.plan_job(tokens, prefix, dataclasses.replace(boot, fixed={a: fa, b: fb}), BLOCKS, CARDS, GEO, [rows], room)
            del n
            if plan.k != k:
                continue
            if best is None or plan.total_s < best:
                best = plan.total_s
    return best


def test_job_plan_is_the_minimum_over_split_and_rows():
    boot = P.boot_plan(BLOCKS, CARDS, ("v100a", "v100b"), GEO, 1 << 20)
    plan = P.plan_job(200000, 0, boot, BLOCKS, CARDS, GEO, [16384, 32768, 65536])
    # an independent sweep: every split k and every chunk size priced the planner's way, the planner's choice is the least total
    a, b = boot.order
    fa, fb = boot.fixed[a], boot.fixed[b]
    totals = []
    for k in range(max(fa) + 1, min(fb) + 1):
        for rows in (16384, 32768, 65536):
            sa, sb = list(range(k)), list(range(k, 40))
            st_a = [i for i in sa if i not in fa]
            st_b = [i for i in sb if i not in fb]
            n = -(-200000 // rows)
            cs = [(P.stage_cost(CARDS[a], BLOCKS, sa, st_a, rows, c * rows, True, GEO),
                   P.stage_cost(CARDS[b], BLOCKS, sb, st_b, rows, c * rows, False, GEO)) for c in range(n)]
            tot = cs[0][0].ms + sum(max(cs[c + 1][0].ms, cs[c][1].ms) for c in range(n - 1)) + cs[-1][1].ms
            totals.append((tot / 1000.0, k, rows))
    best = min(totals)
    assert plan.total_s == pytest.approx(best[0], rel=1e-12)
    assert (plan.k, plan.rows) == (best[1], best[2])
    assert "PDV100-PLAN job" in plan.line and plan.tok_s > 0


def test_slow_link_gets_fewer_streamed_blocks():
    boot = P.boot_plan(BLOCKS, CARDS, ("v100a", "v100b"), GEO, 1 << 20)
    plan = P.plan_job(200000, 0, boot, BLOCKS, CARDS, GEO, [32768])
    a, b = boot.order
    streamed_a = [i for i in range(plan.k) if i not in boot.fixed[a] and BLOCKS[i].moe]
    streamed_b = [i for i in range(plan.k, 40) if i not in boot.fixed[b] and BLOCKS[i].moe]
    assert len(streamed_b) < len(streamed_a), "the x4 card (3.3 GB/s) streams fewer blocks than the x16 card"


def test_resident_room_cuts_the_stream():
    boot = P.boot_plan(BLOCKS, CARDS, ("v100a", "v100b"), GEO, 1 << 20)
    no = P.plan_job(200000, 0, boot, BLOCKS, CARDS, GEO, [32768])
    yes = P.plan_job(200000, 0, boot, BLOCKS, CARDS, GEO, [32768], job_room_mib={"v100a": 4200.0, "v100b": 4200.0})
    assert sum(len(v) for v in yes.resident.values()) >= 2
    assert yes.total_s < no.total_s


def test_short_prompt_floor():
    boot = P.boot_plan(BLOCKS, CARDS, ("v100a", "v100b"), GEO, 1 << 20)
    plan = P.plan_job(300, 0, boot, BLOCKS, CARDS, GEO, [300, 32768])
    assert plan.chunks == 1 and plan.rows == 300
    ca, cb = plan.first_chunk
    st_b = [i for i in range(plan.k, 40) if i not in boot.fixed["v100b"]]
    pre = min(ca.ms, 2 * max((BLOCKS[i].nbytes for i in st_b), default=0) / (CARDS["v100b"].h2d_gbs * 1e6))
    assert plan.floor_s == pytest.approx((ca.ms + max(cb.compute_ms, cb.ingress_ms - pre)) / 1000.0, rel=1e-12)
    assert plan.total_s == plan.floor_s
    # a short prompt is bound by the weight stream: almost all of it on the x16 card
    assert ca.bound == "stream"
    assert 2.0 < plan.floor_s < 8.0


def _check_handoff(fn):
    d_fast = {0: 6000.0, 1 << 20: 1500.0}
    v = fn(100000, 50000, 30.0, 2.0, 0.5, d_fast)
    assert v.to_d and v.d_rest_s < v.p_rest_s
    v2 = fn(100000, 50000, 10.0, 2.0, 0.5, d_fast)
    assert not v2.to_d, "P's rest of 10 s beats D's ~19 s: no hand-off"
    v3 = fn(100000, 50000, 30.0, 2.0, 0.5, None)
    assert not v3.to_d and "no measured D rate" in v3.line
    assert "verdict=hand_to_d" in v.line and "verdict=finish_on_p" in v2.line


def test_handoff_follows_user_f1():
    _check_handoff(P.handoff_verdict)


def test_missing_rate_is_named():
    bad = dataclasses.replace(CARDS["v100b"], us_per_token={P.KIND_GDP_MOE: {32768: 6.5}})
    with pytest.raises(P.PlanError, match="no measured compute"):
        P.stage_cost(bad, BLOCKS, [3], [3], 32768, 0.0, True, GEO)
    nolink = dataclasses.replace(CARDS["v100b"], h2d_gbs=0.0)
    with pytest.raises(P.PlanError, match="H2D"):
        P.stage_cost(nolink, BLOCKS, [4], [4], 32768, 0.0, True, GEO)
    with pytest.raises(P.PlanError):
        P.blocks_from(PATTERN, {P.KIND_GDP_MOE: 1})


# ---------------------------------------------------------------------------------------------------------------------------------------
# mutants
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_mutant_sum_instead_of_max_is_caught(monkeypatch):
    monkeypatch.setattr(P.StageCost, "ms", property(lambda self: self.compute_ms + self.ingress_ms))
    with pytest.raises(AssertionError):
        _check_stage(P.stage_cost)


def test_mutant_handoff_rows_on_the_first_stage_is_caught():
    def mutant(card_, blocks, ids, streamed, rows, depth, first, geometry):
        return P.stage_cost(card_, blocks, ids, streamed, rows, depth, not first, geometry)

    with pytest.raises(AssertionError):
        _check_stage(mutant)


def test_mutant_f1_turned_round_is_caught():
    def mutant(*args, **kw):
        v = P.handoff_verdict(*args, **kw)
        if v.d_rest_s is None:
            return v
        return dataclasses.replace(v, to_d=not v.to_d)

    with pytest.raises(AssertionError):
        _check_handoff(mutant)


def test_boot_plan_prices_the_chunks_activations():
    """Device 21.12.: v100a with fixed [0..6] + 2 slots ran out of memory at 8k / 16k chunks -- the activations of the chunk come off the
    room for fixed blocks: the larger the chunk, the fewer fixed blocks; act 0 = the old plan."""
    import dataclasses as _dc

    base = P.boot_plan(BLOCKS, CARDS, ("v100a", "v100b"), GEO, 1 << 20)
    cards = {k: _dc.replace(v, act_mib_per_row=0.5) for k, v in CARDS.items()}
    small = P.boot_plan(BLOCKS, cards, ("v100a", "v100b"), GEO, 1 << 20, rows=4096)
    big = P.boot_plan(BLOCKS, cards, ("v100a", "v100b"), GEO, 1 << 20, rows=16384)
    n = lambda bp: len(bp.fixed["v100a"])   # noqa: E731
    assert n(big) < n(small) <= n(base)
    assert P.boot_plan(BLOCKS, CARDS, ("v100a", "v100b"), GEO, 1 << 20, rows=16384).fixed == base.fixed


def _act_cards(per_row=0.03, work=1500.0, room=15000.0):
    return {k: dataclasses.replace(v, act_mib_per_row=per_row, work_mib=work, room_mib=room) for k, v in CARDS.items()}


def _fits(lay, cards, max_ctx):
    n_attn = sum(1 for b in BLOCKS if b.attn)
    for c in lay.boot.order:
        used = sum(BLOCKS[i].nbytes for i in lay.boot.fixed[c]) / MIB + n_attn * GEO.index_bytes * max_ctx / MIB + cards[c].act_mib(lay.rows)
        if used > cards[c].room_mib + 1e-6:
            return False
    return True


def test_layouts_price_chunk_and_fixed_blocks_together():
    """The longest chunk the measured peaks allow, fixed blocks only in the rest -- every layout fits its cards, a longer
    chunk never fixes more blocks, the best layout of a job is the minimum over the layouts, a long job does not take the shortest chunk."""
    cards = _act_cards()
    ctx = 1 << 20
    top = P.chunk_limit(BLOCKS, cards, ("v100a", "v100b"), GEO, ctx)
    n_attn = sum(1 for b in BLOCKS if b.attn)
    assert top == min(int((cards[c].room_mib - n_attn * GEO.index_bytes * ctx / MIB - cards[c].work_mib) / cards[c].act_mib_per_row)
                      for c in cards)
    rows = [4096, 8192, 16384, 32768, 65536, 131072, 10 ** 9]
    lays = P.layouts([32768, 200000], BLOCKS, cards, ("v100a", "v100b"), GEO, ctx, rows)
    assert lays and lays[0].rows == max(r for r in rows if r <= top) and all(ly.rows <= top for ly in lays)
    assert all(_fits(ly, cards, ctx) for ly in lays)
    n_fixed = [sum(len(ly.boot.fixed[c]) for c in ly.boot.order) for ly in lays]
    assert n_fixed == sorted(n_fixed)                       # the longest chunk first: never more fixed blocks than a shorter one
    for t in (32768, 200000):
        b = P.best_layout(lays, t)
        assert b.jobs[t].total_s == min(ly.jobs[t].total_s for ly in lays if t in ly.jobs)
    assert P.best_layout(lays, 200000).jobs[200000].rows > 4096
    lines = P.layout_lines(lays, [32768, 200000])
    assert any(x.startswith(f"{P.MARK} best 200000 tokens:") for x in lines)


def test_mutant_layout_without_the_chunks_activations_is_caught(monkeypatch):
    """The mutant: the activations of the chunk left out of the boot's room -> a long chunk's layout fixes blocks that do not fit beside it."""
    cards = _act_cards()
    ctx = 1 << 20
    monkeypatch.setattr(P.CardRates, "act_mib", lambda self, rows: 0.0)
    lays = P.layouts([32768], BLOCKS, cards, ("v100a", "v100b"), GEO, ctx, [16384, 65536])
    monkeypatch.undo()
    assert not all(_fits(ly, cards, ctx) for ly in lays)


def test_chunk_limit_needs_a_measured_row_cost():
    with pytest.raises(P.PlanError):
        P.chunk_limit(BLOCKS, CARDS, ("v100a", "v100b"), GEO, 1 << 20)


def test_two_slot_timeline():
    """The P worker's run_chunk: block 1's bytes asked for at the start; when a streamed block is ready the next streamed block's bytes are
    asked for (the copy engine in order); blocks compute in order, a streamed one waits for its bytes. Order 1 2 3 4, streamed 1 3 4:
    fetch 1 [0, 10], compute 1 [10, 15] (fetch 3 asked at 10: [10, 30]), compute 2 [15, 18], compute 3 waits -> [30, 32] (fetch 4 asked at
    30: [30, 40]), compute 4 [40, 41]. Mutant: the next bytes asked for only after the block computed -- longer, caught."""
    order = [1, 2, 3, 4]
    comp = {1: 5.0, 2: 3.0, 3: 2.0, 4: 1.0}
    fetch = {1: 10.0, 3: 20.0, 4: 10.0}
    assert P.two_slot_ms(order, comp, fetch) == 41.0
    assert P.two_slot_ms(order, comp, fetch, start_ms=2.0) == 43.0
    assert P.two_slot_ms(order, comp, {}) == 11.0

    def late(order, compute_ms, fetch_ms, start_ms=0.0):
        S = [b for b in order if b in fetch_ms]
        t = copy = float(start_ms)
        for b in order:
            if b in fetch_ms:
                copy = max(copy, t) + fetch_ms[b]
                t = copy
            t += compute_ms[b]
        return t
    assert late(order, comp, fetch) > P.two_slot_ms(order, comp, fetch)


def _link_cards():
    """v100a fast (13.37 GB/s), v100b slow (3.30 GB/s), the measured compute (us a token by kind at 32k), the stage runs' row cost."""
    us = {P.KIND_GDP_MOE: {4096: 12.8, 32768: 12.2}, P.KIND_ATTN_MOE: {4096: 13.0, 32768: 12.8},
          P.KIND_GDP_NONE: {4096: 6.2, 32768: 6.1}, P.KIND_GDP_DENSE: {4096: 8.7, 32768: 8.6}}
    mk = lambda n, h2d: P.CardRates(name=n, h2d_gbs=h2d, us_per_token=us, idx_us_per_row={131072: 9.3, 1048576: 74.9},  # noqa: E731
                                    attn_us_per_row=2.49, convert_ms_per_block=0.0, kv_gather_gbs=h2d * 0.9, room_mib=10229.0,
                                    act_mib_per_row=0.037, work_mib=850.0, slots_mib=4366.0)
    return {"v100a": mk("v100a", 13.37), "v100b": mk("v100b", 3.30)}


def test_boot_by_links_fixes_the_slow_cards_side():
    """The card whose link cannot hide a MoE block's stream (v100b: 0.61 s of bytes against 0.40 s of compute at 32k)
    streams nothing -- its side all fixed (its slots given back), the split where that side ends; the fast card the rest. Both fit their
    room; the split is the boot's (every job keeps it). Mutant: the rule off (every link 'hides') -> no split, v100b streams -- caught."""
    cards = _link_cards()
    heavy = max((b for b in BLOCKS if b.moe), key=lambda b: b.wire_bytes)
    assert not P.streams_hidden(cards["v100b"], heavy, 32768) and P.streams_hidden(cards["v100a"], heavy, 32768)
    bp = P.boot_by_links(BLOCKS, cards, ("v100a", "v100b"), GEO, 1 << 20, 32768)
    k = bp.split
    assert k is not None and bp.fixed["v100b"] == tuple(range(k, 40))
    assert sum(1 for i in bp.fixed["v100b"] if BLOCKS[i].moe) >= 3
    side_b = BLOCKS[k:]
    need_b = sum(b.nbytes for b in side_b) / MIB + sum(1 for b in side_b if b.attn) * GEO.index_bytes * (1 << 20) / MIB + cards["v100b"].act_mib(32768)
    assert need_b <= cards["v100b"].room_mib + cards["v100b"].slots_mib
    assert BLOCKS[k - 1].nbytes / MIB + need_b > cards["v100b"].room_mib + cards["v100b"].slots_mib   # one more block would not fit
    assert bp.fixed["v100a"] and max(bp.fixed["v100a"]) < k
    plan = P.plan_job(32768, 0, bp, BLOCKS, cards, GEO, [16384, 32768])
    assert plan.k == k
    real = P.streams_hidden
    try:
        P.streams_hidden = lambda card, block, rows: True
        assert P.boot_by_links(BLOCKS, cards, ("v100a", "v100b"), GEO, 1 << 20, 32768).split is None
    finally:
        P.streams_hidden = real


def test_job_chunk_is_the_least_equal_split():
    """The chunk per job: c equal chunks, the least planned total over c (an independent sweep agrees), never above rows_max, never below
    rows_min unless one chunk; a longer job never takes more chunks than its tokens over rows_min."""
    cards = _link_cards()
    bp = P.boot_by_links(BLOCKS, cards, ("v100a", "v100b"), GEO, 1 << 20, 32768)
    for tokens in (3000, 32768, 200000):
        t, c, sec = P.job_chunk(tokens, 0, bp, BLOCKS, cards, GEO, 40000)
        assert t <= 40000 and (t >= 4096 or c == 1) and c == -(-tokens // t)
        best = None
        for cc in range(1, tokens // 4096 + 2):
            tt = -(-tokens // cc)
            if tt > 40000 or (tt < 4096 and cc > 1):
                continue
            t2, c2, s2 = P.job_chunk(tokens, 0, bp, BLOCKS, cards, GEO, tt, rows_min=tt)
            if t2 == tt and (best is None or s2 < best):
                best = s2
        assert sec == pytest.approx(best, rel=1e-9)


def test_card_from_rates_reads_a_stage_run():
    kinds = {0: P.KIND_GDP_DENSE, 1: P.KIND_GDP_DENSE, 2: P.KIND_GDP_NONE, 3: P.KIND_ATTN_MOE, 4: P.KIND_GDP_MOE}
    rates = {"static_gib": 5.0, "h2d_gbs": 13.37, "kv_gather_gbs": 12.09,
             "by_T": {"300": {"peak_gib": 5.2, "block_ms": {"0": 900.0, "1": 3.0, "2": 2.0, "3": 250.0, "4": 7.0}},
                      "16384": {"peak_gib": 6.5, "block_ms": {"0": 150.0, "1": 140.0, "2": 100.0, "3": 210.0, "4": 200.0}},
                      "65536": {"peak_gib": 8.0, "block_ms": {"0": 570.0, "1": 560.0, "2": 400.0, "3": 840.0, "4": 800.0}}}}
    c = P.card_from_rates("v100a", rates, kinds, 10229.0, 4366.0, {131072: 9.3}, 2.49)
    assert 300 not in c.us_per_token[P.KIND_GDP_DENSE]                               # the start-up is no rate
    assert c.us_per_token[P.KIND_GDP_DENSE][65536] == pytest.approx(560.0e3 / 65536)  # the lower of two blocks
    assert c.act_mib_per_row == pytest.approx((8.0 - 6.5) * 1024 / (65536 - 16384))
    assert c.work_mib == pytest.approx((6.5 - 5.0) * 1024 - c.act_mib_per_row * 16384)
    with pytest.raises(P.PlanError):
        P.card_from_rates("x", {**rates, "by_T": {"300": rates["by_T"]["300"]}}, kinds, 1.0, 0.0, {131072: 9.3}, 2.49)
