"""nemochonk-1222 (v100): the prompt arena (formhp_kvstream.ArenaUse / arena_for /
arena_admit) on CPU through the host simulation of the stream kernels (formhp_kvstream_kernels.cuh compiled with g++, as test_formhp_kvstream_1102).

What is pinned:
- The arena holds, for every position of the sequence, the SAME bytes the classic staging gathers from the host copy. The chunk's cells come from the writer's sink,
  the cached prefix is loaded once from the host copy. So the attention's inputs at every pick are the same bytes and the picks come back unchanged.
- Mutants are caught: a chunk written one row off, the cached prefix not loaded, a stale owner's rows after an owner change.
- An owner change reloads; the pass end frees the arena once its prompt is staged to its end.
- The admission rules: one request, the room beside the decided width, too long, PF2b, the credit of a live arena; a short turn on a long cached prefix stages
  its picks where that has cost less on this card than loading the whole prefix for one pass; one line a turn names the way and the MiB.
- What a pass is priced with holds the arena, in every combination of requests; the self-test's second staging is booked before it is made.
- The backend's stage closure takes the arena for its request and falls back to the classic staging when the arena refuses.
- The boot self-test's judge: the tolerance contract with the bit-equal share; a violation turns the arena off.
CPU only."""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

RB = 272          # the packed int8 cell of Mistral Large 5 (1 x 256 + scales)
POOL_ROWS = 4096
SLOTS = 1024


@pytest.fixture()
def ks():
    from flliper.srt import formhp_kvstream as m

    m.reset_holders_for_tests()
    m.reset_arena_for_tests()
    yield m
    m.reset_holders_for_tests()
    m.reset_arena_for_tests()


def _fill(rows, rb, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (rows, rb), dtype=torch.uint8, generator=g)


def make_layer(ks, layer=0, seed=1):
    hk, hv = _fill(POOL_ROWS, RB, seed), _fill(POOL_ROWS, RB, seed + 1)
    ak, av = torch.zeros(SLOTS * 4, RB, dtype=torch.uint8), torch.zeros(SLOTS * 4, RB, dtype=torch.uint8)
    return ks.LayerStream(hk, hv, ak, av, SLOTS, layer=layer)


SP = types.SimpleNamespace(head_num=1, store_dtype=torch.uint8, dtype=torch.uint8)


class _Req:
    def __init__(self, rid):
        self.rid = rid


class Prompt:
    """A prompt of ``end`` cells on scattered host rows; ``cached`` cells of it were in the host copy before it started (a continued conversation)."""

    def __init__(self, ks, layers, end, cached, rid="r1", seed=7):
        self.ks, self.layers, self.end, self.rid, self.req = ks, layers, end, rid, _Req(rid)
        g = torch.Generator().manual_seed(seed)
        self.slots = torch.randperm(POOL_ROWS, generator=g)[:end].to(torch.int32)
        self.g = g
        for ls in layers:
            kb, vb = _fill(cached, RB, seed + 10 + ls.layer), _fill(cached, RB, seed + 20 + ls.layer)
            ls.append(self.slots[:cached], kb, vb)

    def chunk(self, p0, m, write_hook=None, stage_hook=None):
        """One pass of ``m`` rows from position ``p0``: per layer the arena use, the writer (host copy + the armed sink), the staging by the arena -- and the
        classic staging's bytes (the host copy's rows of positions [0, n)) to compare with. Returns the per-layer (arena K, arena V, classic K, classic V, picks)."""
        ks = self.ks
        n = p0 + m
        ks._STAGE["reqs"] = ((p0, self.end - p0),)
        ks._STAGE["arena_cap"] = self.end
        out = []
        ks._TLS_SCOPE.depth = 1
        try:
            for ls in self.layers:
                use = ks.arena_for(types.SimpleNamespace(reqs=[self.req]), ls, SP, [0, m], [n], [self.end], [self.rid])
                assert use is not None
                ls.arena_sink = use.write if write_hook is None else write_hook(use)
                kb, vb = _fill(m, RB, 1000 + p0 + ls.layer), _fill(m, RB, 2000 + p0 + ls.layer)
                loc = self.slots[p0:n]
                ls.append(loc, kb, vb)                             # what MHATokenToKVPoolStreamed.set_kv_buffer does: the host copy, then the sink
                sink, ls.arena_sink = ls.arena_sink, None
                sink(loc, kb, vb)
                sel = torch.randint(-1, n, (m, 16), generator=self.g, dtype=torch.int32)
                got = (use.stage(sel, self.slots[:n], n) if stage_hook is None else stage_hook(use, sel, self.slots[:n], n))
                assert got is not None
                k, v, picks, release = got
                ck, cv = ls.gather_rows(self.slots[:n], "k"), ls.gather_rows(self.slots[:n], "v")   # the classic (identity-order) staging
                out.append((k.reshape(n, -1).clone(), v.reshape(n, -1).clone(), ck, cv, sel, picks))
                release()
        finally:
            ks._TLS_SCOPE.depth = 0
        return out


def _same_at_picks(k, ck, sel):
    live = sel >= 0
    return torch.equal(k[sel[live].long()], ck[sel[live].long()])


def test_the_arena_holds_the_classic_bytes_at_every_position_and_keeps_the_picks(ks):
    ks.note_geometry(RB, 2)
    layers = [make_layer(ks, 0, 1), make_layer(ks, 1, 3)]
    pr = Prompt(ks, layers, end=2600, cached=100)
    for p0, m in ((100, 1024), (1124, 1024), (2148, 452)):
        for k, v, ck, cv, sel, picks in pr.chunk(p0, m):
            assert torch.equal(k, ck) and torch.equal(v, cv)            # every position, K and V
            assert torch.equal(picks, sel)                              # the picks are positions, unchanged
            assert _same_at_picks(k, ck, sel)
    st = ks.take_arena_stats()
    assert st["prefix_cells"] == 2 * 100                                # the cached prefix loaded ONCE per layer, the chunks never again
    assert st["uses"] == 6 and not st["fallbacks"]
    # the pass end after the last chunk (n == end): the prompt is staged to its end, the arena is freed
    ks.stage_pass_end()
    assert not [h for h in ks._HOLD.values() if h.arena]


def test_mutant_a_chunk_written_one_row_off_is_caught(ks):
    ks.note_geometry(RB, 1)
    layers = [make_layer(ks)]
    pr = Prompt(ks, layers, end=600, cached=0)

    def off_by_one(use):
        def w(loc, kb, vb):
            use._rows(use.h.k, use.p0 + 1, use.p0 + 1 + use.m - 1).copy_(kb[: use.m - 1])
            use._rows(use.h.v, use.p0, use.p0 + use.m).copy_(vb)
            use.written = True
        return w

    (k, v, ck, cv, sel, picks), = pr.chunk(0, 600, write_hook=off_by_one)
    assert not torch.equal(k, ck) and torch.equal(v, cv)


def test_mutant_the_cached_prefix_not_loaded_is_caught(ks):
    ks.note_geometry(RB, 1)
    layers = [make_layer(ks)]
    pr = Prompt(ks, layers, end=900, cached=300)

    def no_prefix(use, sel, slots, n):
        use._rows(use.h.k, 0, use.p0).fill_(0xAB)   # memory that never held the prefix (torch.empty's content is arbitrary)
        use.h.valid[use.li] = use.p0          # pretend the prefix were there: the load is skipped
        return use.stage(sel, slots, n)

    (k, v, ck, cv, sel, picks), = pr.chunk(300, 600, stage_hook=no_prefix)
    assert not torch.equal(k[:300], ck[:300]) and torch.equal(k[300:], ck[300:])


def test_an_owner_change_reloads_and_a_stale_owner_is_never_read(ks):
    ks.note_geometry(RB, 1)
    layers = [make_layer(ks)]
    a = Prompt(ks, layers, end=1200, cached=0, rid="a", seed=7)
    b = Prompt(ks, layers, end=1200, cached=0, rid="b", seed=9)
    (k, v, ck, cv, s, p), = a.chunk(0, 500)
    assert torch.equal(k, ck)
    (k, v, ck, cv, s, p), = b.chunk(0, 500)                            # another prompt takes the arena: its own rows only
    assert torch.equal(k, ck)
    before = ks.take_arena_stats()["prefix_cells"]
    (k, v, ck, cv, s, p), = a.chunk(500, 500)                          # a resumes: its 500 earlier cells come back from the host copy
    assert torch.equal(k, ck)
    st = ks.take_arena_stats()
    assert st["prefix_cells"] - before == 500 and st["owner_changes"] == 2
    # MUTANT: the old owner's rows kept on a change (no reset) would hand b's cells to a
    h = next(h for h in ks._HOLD.values() if h.arena)
    assert h.arena_rid == "a" and h.valid == [1000]


def test_another_text_under_the_same_id_never_reads_the_first_ones_cells(ks):
    """A caller ends his request between two passes of its prompt and sends another text under the same id at once: nobody has looked for prompts that are gone in between. MUTANT (the id alone says whose cells
    they are): the first 300 cells are the other text's."""
    ks.note_geometry(RB, 1)
    layers = [make_layer(ks)]
    a = Prompt(ks, layers, end=1200, cached=0, rid="mine", seed=7)
    (k, v, ck, cv, s, p), = a.chunk(0, 500)
    assert torch.equal(k, ck)
    b = Prompt(ks, layers, end=1200, cached=300, rid="mine", seed=9)
    (k, v, ck, cv, s, p), = b.chunk(300, 400)
    assert torch.equal(k, ck) and torch.equal(v, cv)
    before = ks.take_arena_stats()["prefix_cells"]
    (k, v, ck, cv, s, p), = b.chunk(700, 500)
    assert torch.equal(k, ck) and ks.take_arena_stats()["prefix_cells"] == before, "its own next pass loads nothing again"


def test_the_admission_rules(ks, monkeypatch):
    ks.note_geometry(RB, 8)
    ks._STAGE["reqs"] = ((0, 59000),)
    ks.note_arena_backend(False)
    assert ks.arena_admit(4096, 10 ** 12, 0) == 0 and ks._STAGE["arena_why"] == "backend"   # a backend that does not read the arena never books it
    ks.note_arena_backend(True)
    mib = 2 ** 20
    ks._STAGE["reqs"] = ((0, 59000),)
    need = 8 * 59000 * 2 * RB
    assert ks.arena_admit(4096, need + mib, 0) == need and ks._STAGE["arena_cap"] == 59000
    assert ks.arena_admit(4096, need + mib, 30 * mib) == need - 30 * mib          # less the classic staging it replaces
    assert ks.arena_admit(4096, need - mib, 0) == 0 and ks._STAGE["arena_cap"] == 0 and ks._STAGE["arena_why"] == "room"
    # nemochonk-1222: several requests -- the LONGEST owns the arena, the others keep the classic staging (device: a 1-token
    # HEALTH_CHECK beside kalt59-2's first chunk refused the arena for the whole prompt)
    ks._STAGE["reqs"] = ((0, 1), (0, 59000))
    assert ks.arena_admit(4096, 10 * need, 0) == need and ks._STAGE["arena_cap"] == 59000      # the 1-token request has no prefix: no classic part
    ks._STAGE["reqs"] = ((300, 2000), (0, 59000))
    rest = ks.staging_bytes(ks.capacity_cells(2300, 2000)) + ks._seq_price_persist(300, 2000, 4096, credit=True)
    assert rest > 0 and ks.arena_admit(4096, 10 * need, 0) == need + rest                      # the other request's classic pair stays booked
    ks._STAGE["reqs"] = ((0, 300000),)
    assert ks.arena_admit(4096, 100 * need, 0) == 0 and ks._STAGE["arena_why"] == "too-long"
    ks._STAGE["reqs"] = ((0, 59000),)
    assert ks.arena_admit(4096, 10 * need, 0, pf2b=True) == 0 and ks._STAGE["arena_why"] == "pf2b"
    monkeypatch.setenv("FLLIPER_FORMHP_KVS_ARENA", "0")
    assert ks.arena_admit(4096, 10 * need, 0) == 0 and ks._STAGE["arena_why"] == "switch-off"
    monkeypatch.delenv("FLLIPER_FORMHP_KVS_ARENA")
    # a live, idle arena pays it: admitted with nothing more to book, credited -- inside the kept pool or NOT (nemochonk-1222, device 3966f2b9c4:
    # the first form wanted the pass to stay in the kept pool, CHUNK-FIT asked at 8127 rows behind passes of 7082 = a WIDEN, the live 244 MiB arena was
    # priced again, "room ... 0 MiB are left", refused and freed: the four deepest passes staged from the host)
    ks._STAGE["reqs"] = ((0, 59000),)
    h = ks.StageHolder(("cpu", 0, 1, "arena"), layers=8, arena=True)
    h.k = h.v = torch.empty(0)
    h.cap, h.row_bytes, h.in_pool, h.stream = 60000, RB, False, 0
    ks._HOLD[h.key] = h
    from flliper.srt import formhp_pfpool as _pp

    monkeypatch.setattr(_pp, "pass_stays_in_kept_pool", lambda rows, st: False)   # MUTANT of the old rule: this refused
    assert ks.arena_admit(8127, 0, 0) == 0 and ks._STAGE["arena_cap"] == 59000 and ks._STAGE["arena_credit"] == 1
    h.cap = 50000                                                                 # too short for the prompt: no credit
    assert ks.arena_admit(8127, 0, 0) == 0 and ks._STAGE["arena_why"] == "room"
    h.cap = 60000
    ks._HOLD[h.key] = h                                                           # the refusal freed the idle arena: put it back
    h.k = h.v = torch.empty(0)
    assert ks.arena_admit(8127, 0, 0) == 0 and ks._STAGE["arena_credit"] == 1
    assert not ks._held_credit(100, 4096)                                          # the classic credit never counts an arena
    ks.stage_pass_end()
    assert ks._STAGE["arena_cap"] == 0 and ks._STAGE["arena_credit"] == 0          # the admission belongs to its pass


def test_a_pass_without_a_decision_makes_no_arena_by_the_word_of_one_that_never_ran(ks, monkeypatch):
    """A prompt of 3 000 cells is decided with an arena and its pass never launches; a question of ten rows goes without a decision. MUTANT (the admission is left standing): it makes an arena of 2 000 cells nobody has booked."""
    from flliper.srt import formhp_scheduler_hooks as SH

    ks.note_geometry(RB, 2)
    ks.note_arena_backend(True)
    ks._STAGE["reqs"] = ((0, 3000),)
    assert ks.arena_admit(4096, 1 << 40, 0) > 0 and ks.arena_admitted() == 3000
    fit = types.SimpleNamespace(short_rest=lambda rows, width: None)
    monkeypatch.setattr(SH, "short_rest_on", lambda: True)
    monkeypatch.setattr(SH, "_short_rest", lambda self, fit: ("the card is short", 10, 100, 50))
    assert SH.short_rest_width(types.SimpleNamespace(), fit) is None and ks.arena_admitted() == 3000                  # sized the long way: not this one's to take
    monkeypatch.setattr(SH, "_short_rest", lambda self, fit: (None, 10, 100, 1000))
    assert SH.short_rest_width(types.SimpleNamespace(), fit) == SH.SHORT_REST_ROWS
    ks._TLS_SCOPE.depth = 1
    try:
        assert ks.arena_for(None, make_layer(ks), SP, [0, 10], [2000], [2000], ["r"]) is None
    finally:
        ks._TLS_SCOPE.depth = 0
    assert not [h for h in ks._HOLD.values() if h.arena and h.k is not None]
    assert ks.arena_admitted() == 0 and ks._STAGE["arena_credit"] == 0


def _live(ks, cap, valid):
    h = ks.StageHolder(("cpu", 0, 1, "arena"), layers=8, arena=True)
    h.k = h.v = torch.empty(0)
    h.cap, h.row_bytes, h.in_pool, h.stream, h.valid = cap, RB, False, 0, [valid] * 8
    ks._HOLD[h.key] = h
    return h


@pytest.mark.parametrize("prefix,left,arena", [
    (155136, 34, False), (156480, 233, False), (162560, 301, False), (158272, 915, False), (155136, 2048, False),     # c11's turns at depth: one pass, a long prefix
    (155136, 2049, True), (155136, 9000, True), (100000, 20000, True),                                                   # most of the prompt, or several passes
    (0, 59000, True), (0, 1, True),                                                                                       # nothing cached: nothing to load
    (1088, 34, True), (59254, 136, True), (70000, 136, True), (79000, 136, False)])                                      # a short prefix costs less than finding the picks
def test_a_short_turn_stages_its_picks_and_a_prompt_of_passes_keeps_the_arena(ks, prefix, left, arena):
    ks.note_geometry(RB, 8)
    ks.note_arena_backend(True)
    ks._STAGE["reqs"] = ((prefix, left),)
    extra = ks.arena_admit(8192, 10 ** 12, 0)
    assert (ks._STAGE["arena_cap"] == prefix + left) == arena and (extra > 0) == arena
    assert arena or ks._STAGE["arena_why"] == "short-turn"


def test_the_last_short_pass_of_a_long_prompt_stays_on_its_arena(ks):
    ks.note_geometry(RB, 8)
    ks.note_arena_backend(True)
    ks._STAGE["reqs"] = ((155000, 500),)
    _live(ks, 155500, 155000)                                                     # the prompt's earlier passes filled it up to here
    assert ks.arena_admit(8192, 0, 0) == 0 and ks._STAGE["arena_cap"] == 155500 and ks._STAGE["arena_credit"] == 1
    h = _live(ks, 155500, 90000)                                                  # another prompt's: this turn would load its whole prefix into it
    assert ks.arena_admit(8192, 0, 0) == 0 and ks._STAGE["arena_why"] == "short-turn" and h.k is None


def test_the_switch_and_a_second_request_beside_the_turn(ks, monkeypatch):
    ks.note_geometry(RB, 8)
    ks.note_arena_backend(True)
    ks._STAGE["reqs"] = ((0, 1), (155136, 200))
    assert ks.arena_admit(8192, 10 ** 12, 0) == 0 and ks._STAGE["arena_why"] == "short-turn"
    monkeypatch.setenv("FLLIPER_FORMHP_KVS_SHORT_TURN", "0")
    assert ks.arena_admit(8192, 10 ** 12, 0) > 0 and ks._STAGE["arena_cap"] == 155336
    from flliper.srt import formhp_pf2b_switches as S

    assert "FLLIPER_FORMHP_KVS_SHORT_TURN" in S.NAMES


def test_what_passes_picked_and_cost_is_what_the_start_values_say(ks):
    """(rows, cells of the prompt, cells a layer picked, card ms a layer) of c9-c11's predecessors: medians of 32 to 309 passes each."""
    ks.note_geometry(RB, 8)
    c = ks.WayCosts()
    for rows, n, cells, ms in ((41, 58872, 12465, 1.11), (118, 59273, 16368, 1.23), (153, 59390, 17542, 1.26)):
        assert abs(c.picked(rows, n) / cells - 1.0) < 0.35 and abs(c.v["find"] + c.v["mb"] * cells * 544 / 1e6 - ms) < 0.35, rows


def test_the_way_follows_what_the_two_ways_have_cost_not_a_depth(ks):
    ks.note_geometry(RB, 8)
    turn = (59254, 136, 8192)
    assert ks.arena_short_turn(*turn) == ""
    for _ in range(12):                                                           # a link of a third of the speed: moving a prefix weighs more
        ks.WAY_COSTS.note_load(100000, 3 * 0.0532 * 54.4, 0.15)
    assert "its picks" in ks.arena_short_turn(*turn) and ks.WAY_COSTS.n["mb"] == 12
    ks.WAY_COSTS.__init__()
    deep = (155136, 200, 8192)
    assert ks.arena_short_turn(*deep)
    for _ in range(12):                                                           # a card that finds the cells slowly: the whole prefix is the shorter way
        ks.WAY_COSTS.note_picks(200, 155336, 19000, 6.0, 0.8)
    assert ks.arena_short_turn(*deep) == ""


def test_one_odd_pass_decides_nothing_and_what_was_not_measured_teaches_nothing(ks):
    ks.note_geometry(RB, 8)
    c = ks.WayCosts()
    c.note_load(100000, 5000.0, 90.0)
    assert c.v["mb"] <= 1.75 * c.START["mb"] and c.v["load"] <= 1.75 * c.START["load"]
    c = ks.WayCosts()
    c.note_picks(100, 60000, 0, -1.0, 0.0)                                        # nothing counted, no event resolved, no host time
    c.note_picks(1000, 1500, 1500, 0.0, -1.0)                                     # names every cell: no word on how many it would
    c.note_load(1000, 0.4, 0.0)                                                   # half a MB: the launch, not the link
    assert c.v == c.START and not any(c.n.values())


class _Ev:
    def __init__(self, t, ready=True):
        self.t, self.ready = t, ready

    def query(self):
        return self.ready

    def elapsed_time(self, other):
        return other.t - self.t


def test_the_rounds_own_figures_are_what_it_learns(ks):
    ks.note_geometry(RB, 8)
    ks._ATT.update(calls=2, cmp_calls=2, m_sum=400, n_sum=2 * 160200, stage_h=2.0, ev=[(_Ev(0), _Ev(2.0), _Ev(3)), (_Ev(0), _Ev(9, False), _Ev(9, False))],
                   cmp_cnt=[(torch.tensor([20000]), _Ev(0)), (torch.tensor([30000]), _Ev(0, False))], ld_calls=2, ld_cells=300000, ld_h=0.6,
                   ld_ev=[((_Ev(0), _Ev(5.0)), 150000), ((_Ev(0), _Ev(0, False)), 150000)])
    seen = []
    ks.WAY_COSTS.note_picks = lambda *a: seen.append(("picks", *a))
    ks.WAY_COSTS.note_load = lambda *a: seen.append(("load", *a))
    try:
        txt = ks.take_attn_stage()
    finally:
        del ks.WAY_COSTS.note_picks, ks.WAY_COSTS.note_load
    assert seen == [("load", 150000.0, 5.0, 0.3), ("picks", 200.0, 160200.0, 20000.0, 2.0, 1.0)]       # a layer; what the card has not finished is left out
    assert "arena_load=0.6/5.0/2 arena_load_mib=155" in txt and ks._ATT["ld_calls"] == 0 and ks._ATT["ld_ev"] == []


def _way(caplog):
    got = [r.getMessage() for r in caplog.records if " WAY " in r.getMessage()]
    caplog.clear()
    return got


def test_one_line_a_turn_names_the_way_and_the_mib(ks, caplog):
    caplog.set_level("INFO")
    layers = [make_layer(ks, layer=l, seed=1 + 7 * l) for l in range(2)]
    ks.note_geometry(RB, 2)
    ks.note_arena_backend(True)
    p = Prompt(ks, layers, end=1000, cached=700)
    ks._STAGE["reqs"] = ((700, 300),)
    assert ks.arena_admit(200, 10 ** 9, 0) > 0                                    # two passes: the arena
    p.chunk(700, 200)
    ks.stage_pass_end()
    (line,) = _way(caplog)
    assert "rows=200 prefix=700 way=whole prefix (arena) moved=1 MiB" in line and "a layer: picks" in line
    ks._STAGE["reqs"] = ((900, 100),)
    assert ks.arena_admit(200, 10 ** 9, 0) == 0 and ks._STAGE["arena_credit"] == 1
    p.chunk(900, 100)
    ks.stage_pass_end()
    assert _way(caplog) == []                                                     # its later pass on the live arena moves nothing: no line
    ks.note_geometry(RB, 8)
    ks._STAGE["reqs"] = ((155136, 200), (300, 50))
    assert ks.arena_admit(8192, 10 ** 12, 0) == 0
    for cells, ready in ((20000, True), (22000, True), (1, False)):
        ks.note_compact(155336, 155336, (torch.tensor([cells]), _Ev(0, ready)))
    ks.note_compact(350, 350, (torch.tensor([77]), _Ev(0)))                       # the request beside it
    ks.stage_pass_end()
    (line,) = _way(caplog)
    assert "way=picks moved=~87 MiB (21000 cells a layer, 2 of 8 counted)" in line and "| short-turn |" in line, line
    ks._STAGE["reqs"] = ((0, 3000),)
    ks.arena_admit(8192, 10 ** 12, 0)
    ks.stage_pass_end()
    assert _way(caplog) == []                                                     # nothing cached: nothing was moved


def test_what_a_pass_stages_is_priced_with_the_arena_in_every_way(ks, monkeypatch):
    """c11: 42 of 43 "priced 102 MiB, ran 671 MiB  <-- UNDER-PRICED" were passes whose arena the width decision HAD booked: the comparison left it out."""
    ks.note_geometry(RB, 8)
    ks.note_arena_backend(True)
    cell, cases = 2 * RB, []
    for reqs, rows in ((((155000, 20000),), 8192),                               # several passes on a cached prefix
                       (((0, 59000),), 7359), (((300, 2000), (0, 59000)), 8192), # a cold prompt; one beside a short turn that stages the classic way
                       (((59254, 136),), 8192)):
        ks._STAGE["reqs"] = reqs
        classic = max((ks._seq_price_persist(p, r, rows) for p, r in reqs if p > 0), default=0)
        ks.note_priced(classic)
        extra = ks.arena_admit(rows, 10 ** 12, classic)
        ks.note_priced_arena(extra)
        end = ks._STAGE["arena_cap"]
        assert end > 0 and extra > 0
        ks.note_arena_made(8 * end * cell)                                        # what ArenaUse.stage notes for the pass that made it
        others = [(p, r) for p, r in reqs if p > 0 and p + r != end]
        for p, r in others:
            ks.note_staged(ks._seq_price_persist(p, r, rows))                     # and the other request's classic staging beside it
        ran = ks.take_staged_peak()
        assert ran == 8 * end * cell + sum(ks._seq_price_persist(p, r, rows) for p, r in others)
        assert "UNDER-PRICED" not in ks.staging_line(ks.priced(), ran), (reqs, ks.priced(), ran)
        assert "UNDER-PRICED" in ks.staging_line(ks.priced() - extra, ran) or extra < 2 ** 20     # MUTANT: the arena left out again
        cases.append(end)
        ks.stage_pass_end()
    assert ks.take_staged_peak() == 0 and len(cases) == 4
    src = open(__import__("flliper.srt.formhp_chunk_fit", fromlist=["x"]).__file__, encoding="utf-8").read()
    assert "_ks_ar.note_priced_arena(_ar_extra)" in src


def test_the_self_tests_second_staging_is_booked_first_or_waits(ks, monkeypatch):
    from flliper.srt import formhp_vram_ledger as vl

    ks.note_geometry(RB, 8)
    ks.note_priced(0)
    booked = []

    class _Scope:
        def __init__(self, name, mib):
            self.name, self.mib = name, mib

        def __enter__(self):
            booked.append((self.name, self.mib))

        def __exit__(self, *a):
            booked.append("closed")

    monkeypatch.setattr(vl, "scope", lambda name, mib, lent=False: _Scope(name, mib))
    with ks.arena_selftest_scope(1024, 2048, 1024) as room:
        assert room is True and len(booked) == 1
        want = 1024 * 2 * RB + ks.compact_scratch_bytes(1024 * 2048, 4, 1024)
        assert ks.priced() == want and booked[0][1] == want / 2 ** 20 and want > 30 * 2 ** 20     # c11's first pass: "priced 0 MiB, ran 35 MiB"
    assert booked[-1] == "closed"

    def refuse(name, mib, lent=False):
        raise RuntimeError("no room")

    monkeypatch.setattr(vl, "scope", refuse)
    with ks.arena_selftest_scope(1024, 2048, 1024) as room:
        assert room is False and ks.priced() == want
    assert ks.arena_selftest_due(1024)                                            # still due


def test_arena_for_refuses_by_name(ks):
    ks.note_geometry(RB, 1)
    ls = make_layer(ks)
    ks._TLS_SCOPE.depth = 1
    try:
        assert ks.arena_for(None, ls, SP, [0, 10], [10], [100], ["r"]) is None      # not admitted: silent (the pass never asked)
        ks._STAGE["arena_cap"] = 100
        assert ks.arena_for(None, ls, SP, [0, 10, 20], [10, 10], None, ["r", "s"]) is None       # no end lengths
        assert ks.arena_for(None, ls, SP, [0, 10], [10], [200], ["r"]) is None       # end above the admission
        assert ks.arena_for(None, ls, SP, [0, 10], [10], [100], [None]) is None
        fb = ks.take_arena_stats()["fallbacks"]
        assert fb == {"requests": 1, "unbooked": 1, "inputs": 1}, fb
    finally:
        ks._TLS_SCOPE.depth = 0
    ks._STAGE["arena_cap"] = 100
    assert ks.arena_for(None, ls, SP, [0, 10], [10], [100], ["r"]) is None           # outside a pass scope
    assert ks.take_arena_stats()["fallbacks"]["no-pass-scope"] == 1


def test_the_backend_stage_takes_the_arena_and_falls_back_to_the_classic_staging(ks, monkeypatch):
    from flliper.srt.layers.attention import sparse_mqa_backend as B

    ks.note_geometry(RB, 1)
    ls = make_layer(ks)
    slots = torch.randperm(POOL_ROWS)[:300].to(torch.int32)
    monkeypatch.setattr(ks, "pool_streams", lambda pool: SP)
    monkeypatch.setattr(ks, "layer_stream", lambda pool, lid: ls)
    fake = types.SimpleNamespace(token_to_kv_pool=object())
    layer = types.SimpleNamespace(layer_id=0)
    fb = types.SimpleNamespace(kvs_end_lens=[300], rids=["r"])
    ks._STAGE["arena_cap"] = 300
    ks._TLS_SCOPE.depth = 1
    try:
        resolve, stage = B.SparseMqaAttnBackend._streamed(fake, layer, False, fb, [0, 300], [300])
        assert resolve is None and stage.arena is not None and ls.arena_sink == stage.arena.write
        kb, vb = _fill(300, RB, 5), _fill(300, RB, 6)
        ls.append(slots, kb, vb)
        ls.arena_sink(slots, kb, vb)
        sel = torch.randint(-1, 300, (300, 8), dtype=torch.int32)
        k, v, picks, rel = stage(0, sel, slots, 300)
        assert torch.equal(picks, sel) and torch.equal(k.reshape(300, -1), kb) and stage.arena.served
        rel()
        # a write that never came (the sink not called): the classic staging serves, named
        resolve, stage = B.SparseMqaAttnBackend._streamed(fake, layer, False, fb, [0, 300], [300])
        calls = []
        stage_classic = stage.classic
        monkeypatch.setattr(stage, "classic", stage_classic)
        got = stage(0, sel, slots, 300)
        assert got is not None and not stage.arena.served
        got[3]()
        assert ks.take_arena_stats()["fallbacks"].get("not-written") == 1
        assert ls.arena_sink is None                                        # never armed beyond its store
    finally:
        ks._TLS_SCOPE.depth = 0


def test_the_writer_feeds_the_sink_and_chunk_fit_books_the_arena_beside_its_width():
    import pathlib

    from flliper.srt import formhp_chunk_fit as CF
    from flliper.srt import formhp_kvstream as K

    src = pathlib.Path(K.__file__).read_text()
    # behind either form of the store (v100-1224: one launch, or the quantiser and the append): the sink takes the rows it wrote
    assert "                ls.own = (loc.reshape(-1), kb, vb)\n            sink = ls.arena_sink\n            if sink is not None:" in src
    assert src.index("                ls.append(loc.reshape(-1), kb, vb)\n            elif n <= OWN_ROWS:") < src.index("            sink = ls.arena_sink\n")
    assert "                ls.arena_sink = None\n                sink(loc.reshape(-1), kb, vb)" in src
    cf = pathlib.Path(CF.__file__).read_text()
    assert "_ar_left = int(avail) - int(eff) - plan_line_mib() * MIB" in cf
    assert "_ar_extra = int(_ks_ar.arena_admit(int(rows), _ar_left, int(stg_now), pf2b=bool(_stage_pass_now()), soft_bytes=_ar_soft))" in cf
    assert "eff = int(eff) + _ar_extra\n                _hold_b = int(_hold_b) + _ar_extra" in cf


def test_the_self_test_judge(ks, caplog):
    import logging

    x = torch.randn(64, 2, 32).to(torch.bfloat16)
    with caplog.at_level(logging.INFO):
        assert ks.arena_selftest_judge(x.clone(), x, 300, 3)
    assert f"{x.numel()} of {x.numel()} values bit-equal" in caplog.text and ks.take_arena_stats()["selftest"] == "OK"
    assert not ks.arena_selftest_due(300)                               # once a process
    ks.reset_arena_for_tests()
    assert ks.arena_selftest_due(300) and not ks.arena_selftest_due(ks.ARENA_SELFTEST_MAX_CELLS + 1)
    # MUTANT: O(1) off -- FAILED, the arena off for the process
    assert not ks.arena_selftest_judge(x + 3.0, x, 300, 3)
    assert ks.take_arena_stats()["selftest"] == "FAILED" and not ks.arena_on()


def test_a_failed_self_test_ends_the_arena_for_the_running_pass_too(ks):
    """Before (23.12.): the judge turned the arena off for the passes behind; the running pass's further layers went on reading it, and it stayed on the card until the pass's end."""
    ks.note_geometry(RB, 2)
    layers = [make_layer(ks, 0, 1), make_layer(ks, 1, 3)]
    ks._STAGE["reqs"], ks._STAGE["arena_cap"], ks._TLS_SCOPE.depth = ((0, 600),), 600, 1
    try:
        use = ks.arena_for(None, layers[0], SP, [0, 600], [600], [600], ["r1"])
        x = torch.randn(8, 2, 32)
        assert use is not None and not ks.arena_selftest_judge(x + 3.0, x, 600, 0)
        use.release()
        assert not [h for h in ks._HOLD.values() if h.arena and h.k is not None]
        assert ks.arena_for(None, layers[1], SP, [0, 600], [600], [600], ["r1"]) is None
    finally:
        ks._TLS_SCOPE.depth = 0


def test_a_second_small_request_in_the_pass_keeps_the_arena_for_the_prompt(ks, monkeypatch):
    """nemochonk-1222: device, kalt59-2's first chunk shared its pass with a 1-token
    HEALTH_CHECK, no arena for the whole prompt. Now the pass's LONGEST prompt owns the arena: the store's cells of ITS rows
    go into it, the other request stages the classic way."""
    from flliper.srt.layers.attention import sparse_mqa_backend as B

    ks.note_geometry(RB, 1)
    ls = make_layer(ks)
    slots = torch.randperm(POOL_ROWS)[:301].to(torch.int32)
    hc_slot, pr_slots = slots[:1], slots[1:]                  # the health check's one cell, the prompt's 300
    monkeypatch.setattr(ks, "pool_streams", lambda pool: SP)
    monkeypatch.setattr(ks, "layer_stream", lambda pool, lid: ls)
    fake = types.SimpleNamespace(token_to_kv_pool=object())
    layer = types.SimpleNamespace(layer_id=0)
    fb = types.SimpleNamespace(kvs_end_lens=[1, 300], rids=["HEALTH_CHECK_x", "kalt59-2"])
    ks._STAGE["arena_cap"] = 300
    ks._TLS_SCOPE.depth = 1
    try:
        resolve, stage = B.SparseMqaAttnBackend._streamed(fake, layer, False, fb, [0, 1, 301], [1, 300])
        assert stage.arena is not None and stage.arena.b == 1 and stage.arena.r0 == 1 and stage.arena.rid == "kalt59-2"
        kb, vb = _fill(301, RB, 15), _fill(301, RB, 16)          # the store hands BOTH requests' cells
        ls.append(torch.cat([hc_slot, pr_slots]), kb, vb)
        sink, ls.arena_sink = ls.arena_sink, None
        sink(torch.cat([hc_slot, pr_slots]), kb, vb)
        sel = torch.randint(-1, 300, (300, 8), dtype=torch.int32)
        k, v, picks, rel = stage(1, sel, pr_slots, 300)          # the prompt: from the arena
        assert stage.arena.served and torch.equal(picks, sel)
        assert torch.equal(k.reshape(300, -1), kb[1:]) and torch.equal(v.reshape(300, -1), vb[1:])
        rel()
        sel0 = torch.zeros((1, 8), dtype=torch.int32)
        k0, v0, p0, rel0 = stage(0, sel0, hc_slot, 1)            # the health check: the classic staging (its one cell from the host copy)
        assert torch.equal(k0.reshape(-1, RB)[:1], kb[:1])
        rel0()
        # MUTANT: the old single-request rule refused the arena for the whole pass
        assert ks.take_arena_stats()["fallbacks"].get("requests") is None
    finally:
        ks._TLS_SCOPE.depth = 0


# ------------------------------------------------------------------------------------------------ every request of a pass stages (c12)
CPR = 2048        # the cells a row's picks name in operation


def _price(ks, reqs, rows):
    """What CHUNK-FIT books for the coming pass of ``rows`` rows, in its order: the classic staging, then the arena beside it."""
    ks.set_pass_requests(reqs)
    stg = ks.staging_need_bytes(rows, reqs[0][0])
    ks.note_priced(stg)
    extra = ks.arena_admit(rows, 10 ** 12, stg)
    if extra:
        ks.note_priced_arena(extra)
    return ks.priced()


def _run(ks, monkeypatch, reqs, take=None):
    """That pass through the backend's own closure: the bytes its staging really made. ``reqs`` = [(cells cached, rows left), ...], ``take`` = the rows of each now."""
    from flliper.srt.layers.attention import sparse_mqa_backend as B

    ls = make_layer(ks)
    monkeypatch.setattr(ks, "pool_streams", lambda pool: SP)
    monkeypatch.setattr(ks, "layer_stream", lambda pool, lid: ls)
    take = take or [r for _p, r in reqs]
    ends, ctx, bounds = [p + r for p, r in reqs], [p + m for (p, _r), m in zip(reqs, take)], [0]
    for m in take:
        bounds.append(bounds[-1] + m)
    slots = [torch.randperm(POOL_ROWS)[:n].to(torch.int32) for n in ctx]
    fb = types.SimpleNamespace(kvs_end_lens=ends, rids=[f"r{i}" for i in range(len(reqs))])
    ks.take_staged_peak()
    ks._TLS_SCOPE.depth = 1
    try:
        _resolve, stage = B.SparseMqaAttnBackend._streamed(types.SimpleNamespace(token_to_kv_pool=object()), types.SimpleNamespace(layer_id=0), False, fb, bounds, ctx)
        if ls.arena_sink is not None:                                                  # the pool's writer hands the pass's cells to the arena
            new = torch.cat([sl[n - m:] for sl, n, m in zip(slots, ctx, take)])
            ls.arena_sink(new, _fill(bounds[-1], RB, 5), _fill(bounds[-1], RB, 6))
        for b, m in enumerate(take):
            _k, _v, _picks, release = stage(b, torch.randint(-1, ctx[b], (m, CPR), dtype=torch.int32), slots[b], ctx[b])
            release()
    finally:
        ks._TLS_SCOPE.depth = 0
    ran = ks.take_staged_peak()
    ks.stage_pass_end()
    ks.reset_holders_for_tests()
    return ran


@pytest.mark.parametrize("arena", [True, False])
@pytest.mark.parametrize("reqs", [
    [(0, 28)] * 7,                                                                      # c12 pass 26: seven short requests, "priced 0 MiB, ran 1 MiB"
    [(0, 1000), (0, 3000)],                                                             # a cold prompt beside a short one
    [(0, 900)],                                                                         # alone
    [(1500, 34), (0, 700)], [(0, 700), (1500, 34)],                                     # one with a cached prefix, one without
    [(0, 1)], [(0, 1), (0, 2000), (300, 5)]])
def test_a_pass_never_stages_more_than_was_booked_whoever_has_a_prefix(ks, monkeypatch, reqs, arena):
    ks.note_geometry(RB, 1)
    ks.note_arena_backend(True)
    ks.note_stages_all(True)
    ks.note_topk_cells(CPR)
    if not arena:
        monkeypatch.setenv("FLLIPER_FORMHP_KVS_ARENA", "0")
    rows = sum(r for _p, r in reqs)
    booked = _price(ks, reqs, rows)
    ran = _run(ks, monkeypatch, reqs)
    assert 0 < ran <= booked, (ran, booked)                                             # [(1500, 34), (0, 700)]: the second one's pair, made for ITS 700 cells
    if not arena and len(reqs) == 1:
        assert ran == booked                                                            # one request: exact, nothing on top


def test_mutant_the_rule_no_prefix_no_staging_leaves_a_pass_unbooked(ks, monkeypatch):
    ks.note_geometry(RB, 1)
    ks.note_arena_backend(True)
    ks.note_topk_cells(CPR)
    reqs = [(0, 1000), (0, 3000)]
    ks.note_stages_all(False)                                                           # Qwen's rule, as c12 booked
    old, ran = _price(ks, reqs, 4000), _run(ks, monkeypatch, reqs)
    assert ran - old > 30 * 2 ** 20 and "UNDER-PRICED" in ks.staging_line(old, ran)
    assert ks.staging_need_bytes(4000, 0) == 0
    ks.note_stages_all(True)
    assert "UNDER-PRICED" not in ks.staging_line(_price(ks, reqs, 4000), _run(ks, monkeypatch, reqs))


def test_mutant_the_others_pair_at_the_arena_prompts_capacity(ks, monkeypatch):
    """A one-token request beside a long prompt on its arena: its pair was made for the long prompt's end (150k cells = 78 MiB in operation), booked was its own."""
    ks.note_geometry(RB, 1)
    ks.note_arena_backend(True)
    ks.note_stages_all(True)
    ks.note_topk_cells(CPR)
    reqs = [(3000, 900), (0, 1)]
    booked = _price(ks, reqs, 901)
    assert ks._STAGE["arena_cap"] == 3900 and ks._STAGE["priced_cap"] == 1
    ran = _run(ks, monkeypatch, reqs)
    assert ran <= booked
    _price(ks, reqs, 901)
    ks._STAGE["priced_cap"] = 3900                                                      # as note_priced left it
    assert _run(ks, monkeypatch, reqs) - ran == ks.staging_bytes(3899)


def test_a_long_prompts_first_chunk_is_booked_too(ks, monkeypatch):
    """Not the whole prompt runs in the pass: the buffer is made for its end, the scratch for the rows of this pass."""
    ks.note_geometry(RB, 1)
    ks.note_arena_backend(True)
    ks.note_stages_all(True)
    ks.note_topk_cells(CPR)
    monkeypatch.setenv("FLLIPER_FORMHP_KVS_ARENA", "0")
    booked = _price(ks, [(0, 3900)], 1024)
    assert _run(ks, monkeypatch, [(0, 3900)], take=[1024]) == booked == ks.staging_bytes(3900) + ks.compact_scratch_bytes(1024 * CPR, 4, 1024)
    assert ks.staging_need_bytes(1024, 0) == booked
    ks.set_pass_requests(())                                                            # no request list: the first request alone, by its rows
    ks.set_pass(3900)
    assert ks.staging_need_bytes(1024, 0) == booked


def test_the_mistral_backend_says_that_it_stages_every_request(ks):
    from flliper.srt.layers.attention.sparse_mqa_backend import SparseMqaAttnBackend

    pool = types.SimpleNamespace(get_index_k_buffer=None)
    r = types.SimpleNamespace(token_to_kv_pool=pool, req_to_token_pool=types.SimpleNamespace(req_to_token=torch.zeros(1, 8)), device="cpu", model_config=None)
    assert not ks._STAGE["all"]
    SparseMqaAttnBackend(r)
    assert ks._STAGE["all"] and ks._STAGE["arena_backend"]
