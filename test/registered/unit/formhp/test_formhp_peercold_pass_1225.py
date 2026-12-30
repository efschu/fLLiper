# SPDX-License-Identifier: Apache-2.0
"""qwen-1225 (FORMHP-PEERCOLD-PASS): a prompt's pass says whether it deals its cold experts to the partner cards over the shared file at all.

The Qwen with its reserve rows pinned, 25.12.2026: the file is there (a decode round's partner cards compute from it), so the split was on in every prompt pass. It wrote 48 stamps and read the routes back 48 times
where no expert was cold, 11 to 14 ms a pass, and the 3080s ran their pieces from Python for as long as the board might hold a row for them. The Marlin ring, shared with the partner cards, hands them those
experts in a wide pass, as it did before the reserve was pinned; a narrow pass takes them on the 5090.

The rig is the one of FORMHP-WIDE-AFTER-EXCHANGE: the real protocol modules, experts moved between the pieces, every way at once, integer weights -- one number per piece is the right one."""
from __future__ import annotations

import os
import random
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

import test_formhp_pf_relief_1121 as rt
import test_formhp_pfovl_1026 as ovl
import test_formhp_pfpipe_1027 as pipe
import test_formhp_wide_after_exchange_1225 as we
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_pf_relief as pr
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_wide_after_exchange_1225 import _env  # noqa: F401  (the switches of the relief off its environment)

register_cpu_ci(est_time=90, suite="stage-a-test-cpu")

L, OWNER = we.L, we.OWNER


def _rig(monkeypatch, rng, ring=True, relief=True):
    monkeypatch.delenv(PC.PASS_ENV, raising=False)
    r = we.build(rng, monkeypatch, relief=relief)
    if relief and ring:
        r.rl.cpu_store = rt._Store()                                                 # the host's Marlin ring, shared with the partner cards: PfRelief(cpu_store=...)
    r.share = r.host.peer_cold.share
    r.split = r.host.peer_cold
    r.dealt = []
    real = r.split.assign
    r.split.assign = lambda layer, seq, *a, **k: r.dealt.append((layer, seq)) or real(layer, seq, *a, **k)
    return r


def _close(r):
    r.stop.set()
    for t in r.threads:
        t.join(10.0)
    assert not r.errors, r.errors


# ---- the word -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _board():
    sh = PC.create_local({"layers": 2, "rows": 4, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": 128})
    sh.header[3] = 1
    return sh


def test_the_word_names_the_round_it_holds_from():
    sh = _board()
    assert sh.deals(0) and sh.deals(10**6), "a board that says nothing: every pass, as before"
    sh.deal(100, False)
    assert [sh.deals(r) for r in (98, 99, 100, 101, 5000)] == [True, True, False, False, False], "a card still at the pass before reads the stamps of that pass"
    sh.deal(140, True)
    assert [sh.deals(r) for r in (138, 139, 140, 141)] == [False, False, True, True]
    sh.header[3] = 0
    assert not sh.deals(141)
    assert PC.deals_in(types.SimpleNamespace(active=True), 3) and not PC.deals_in(types.SimpleNamespace(active=False), 3) and not PC.deals_in(None, 3)


@pytest.mark.parametrize("raw, way", [(None, "auto"), ("", "auto"), ("auto", "auto"), ("1", "1"), ("on", "1"), ("0", "0"), ("off", "0"), ("what", "auto")])
def test_the_switch(raw, way):
    assert PC.pass_way({} if raw is None else {PC.PASS_ENV: raw}) == way


# ---- the pass -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ring, relief, way, deals", [(True, True, None, False), (False, True, None, True), (False, False, None, True), (True, True, "1", True), (False, True, "0", False)])
def test_where_the_ring_is_shared_a_pass_deals_nothing(monkeypatch, ring, relief, way, deals):
    r = _rig(monkeypatch, random.Random(5), ring=ring, relief=relief)
    try:
        if way is not None:
            monkeypatch.setenv(PC.PASS_ENV, way)
        for T, cuts in ((5, None), (40, None), (40, [16])):
            toy, x, y0 = we.want(monkeypatch, T)
            y = ovl.sequential(r, toy, x, [0])[0] if cuts is None else pipe.wavefront_k(r, toy, x, cuts)[0]
            assert (y == y0).all(), (T, cuts)
        assert bool(r.dealt) == deals and bool(r.peers[OWNER].cold.stats["experts"]) == deals and bool((r.share.owners[:, 0] != 0).any()) == deals
        assert (r.host.peer_cold is r.split) == deals and r.share.deals(r.host._cursor.round) == deals
        if ring and not deals:
            assert r.rl.stats["cpu_experts"] > 0, "the wide passes' cold experts go to the partner card out of the ring"
    finally:
        _close(r)


def test_the_hook_of_the_copies_ahead_comes_back_with_the_split(monkeypatch):
    r = _rig(monkeypatch, random.Random(6))
    try:
        toy, x, y0 = we.want(monkeypatch, 40)
        mine = r.host.cold_stream.next_rows
        for way, hook in (("1", mine), ("0", None), ("1", mine), ("auto", None)):
            monkeypatch.setenv(PC.PASS_ENV, way)
            assert (ovl.sequential(r, toy, x, [0])[0] == y0).all()
            assert r.host.cold_stream.next_rows == (hook or r.rl.next_cpu_rows), way
    finally:
        _close(r)


def test_the_switch_acts_in_the_very_next_pass_on_every_card_and_the_log_names_the_round(monkeypatch, caplog):
    """Ten turns, one pass each: the partner card streams a share in the dealt ones and none in the others, and every turn has its line with the round it holds from."""
    r = _rig(monkeypatch, random.Random(9))
    try:
        toy, x, y0 = we.want(monkeypatch, 40)
        cold, rounds = r.peers[OWNER].cold, []
        for i in range(10):
            monkeypatch.setenv(PC.PASS_ENV, "1" if i % 2 == 0 else "0")
            n, k, rnd = cold.stats["experts"], len(r.dealt), r.host._cursor.round
            with caplog.at_level("INFO"):
                assert (ovl.sequential(r, toy, x, [0])[0] == y0).all()
            assert (cold.stats["experts"] > n, len(r.dealt) - k) == ((True, L) if i % 2 == 0 else (False, 0)), i
            rounds.append(rnd)
        said = [int(m.getMessage().split("from round ")[1].split(" ")[0]) for m in caplog.records if " PASS from round " in m.getMessage()]
        assert said == rounds[1:], "the first pass runs as it was built: no turn"
    finally:
        _close(r)


@pytest.mark.parametrize("seed", range(12))
def test_the_switch_turns_between_two_passes_and_every_piece_is_whole(monkeypatch, seed):
    """Dealt, not dealt, as it is: another way for nearly every piece, the experts moved in between, a pass cut in ranges or not, decode rounds beside."""
    rng = random.Random(9000 + seed)
    r = _rig(monkeypatch, rng, ring=rng.random() < 0.8)
    told = []
    try:
        for step in range(12):
            we.exchange(r, rng)
            way = rng.choice(["1", "0", "auto"])
            monkeypatch.setenv(PC.PASS_ENV, way)
            kind = rng.choice(["decode", "short", "wide", "short+wide", "wave", "wave"])
            told.append((step, way, kind))
            if kind == "decode":
                r.forward(rng.randrange(1, 5))
                continue
            T = rng.randrange(1, 9) if kind == "short" else rng.randrange(17, 62)
            toy, x, y0 = we.want(monkeypatch, T)
            n = len(r.dealt)
            y = pipe.wavefront_k(r, toy, x, [8 * rng.randrange(1, max(2, T // 8))])[0] if kind == "wave" else ovl.sequential(r, toy, x, [0] + ([rng.randrange(1, 9)] if kind == "short+wide" else []))[0]
            assert (y == y0).all(), told
            assert way != "0" or len(r.dealt) == n, told
    finally:
        _close(r)


@pytest.mark.parametrize("wave", [False, True])
def test_while_no_expert_lies_in_host_ram_nothing_is_dealt(monkeypatch, wave):
    """No Marlin ring here: the split is what the cold experts need -- from the pass on in which there is one."""
    r = _rig(monkeypatch, random.Random(8), ring=False)
    try:
        toy, x, y0 = we.want(monkeypatch, 40)
        run = lambda: pipe.wavefront_k(r, toy, x, [16])[0] if wave else ovl.sequential(r, toy, x, [0])[0]  # noqa: E731
        assert (run() == y0).all() and r.dealt
        cold = [(la, e) for la in range(L) for e in range(we.E) if int(r.tmap.tier_of[la, e]) == we.fw.TIER_CPU]
        assert cold and all(we.move(r, la, e, we.fw.TIER_HOST) for la, e in cold)
        del r.dealt[:]
        assert (run() == y0).all() and (run() == y0).all() and not r.dealt and r.host.peer_cold is None
        assert we.move(r, *cold[-1], we.fw.TIER_CPU)
        assert (run() == y0).all() and len(r.dealt) == L and r.host.peer_cold is r.split
        assert we.move(r, *cold[-1], we.fw.TIER_HOST) and (run() == y0).all() and len(r.dealt) == L
    finally:
        _close(r)


def test_a_map_that_sees_a_card_out_of_the_prompt_passes_does_not_say_empty():
    from flliper.srt.formhp_worker_forward import FormhpHostRuntime

    me = object.__new__(FormhpHostRuntime)
    tiers = we.torch.zeros((2, 4), dtype=we.torch.uint8)
    me.tier_map = types.SimpleNamespace(version=1, host_tables=lambda: (tiers, None, None))
    assert me._nothing_in_ram()
    tiers[1, 2] = we.fw.TIER_CPU
    assert me._nothing_in_ram(), "counted once a version"
    me.tier_map.version = 2
    assert not me._nothing_in_ram()
    tiers[1, 2] = 0
    me.tier_map.version, me.tier_map.prefill_view = 3, lambda: types.SimpleNamespace(version=9, host_tables=me.tier_map.host_tables)
    assert not me._nothing_in_ram(), "the V100's experts are the CPU stage's in a prompt's window"


def test_without_a_board_that_knows_the_word_nothing_changes(monkeypatch):
    """A stand-in, or a build of before: the split stays as it was built."""
    r = _rig(monkeypatch, random.Random(7))
    try:
        r.host._peer_cold = types.SimpleNamespace(share=types.SimpleNamespace(active=True))
        monkeypatch.setenv(PC.PASS_ENV, "0")
        r.host._deal_or_not(3)
        assert r.host.peer_cold is r.host._peer_cold
        r.host._peer_cold = None
        r.host._deal_or_not(4)
        assert r.host.peer_cold is None
    finally:
        r.host._peer_cold = r.split
        _close(r)


# ---- the 3080's side ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_3080_runs_its_recorded_pieces_in_a_pass_that_deals_nothing():
    from flliper.srt import formhp_peer_pfgraph as PG

    sh = _board()
    sh.deal(7, False)
    me = object.__new__(PG.PeerPfPieces)
    me.compact_agreed, me.ex, me.g = False, types.SimpleNamespace(pull=False), types.SimpleNamespace(buffer_depth=2, max_uses_per_window=64)
    rt_ = types.SimpleNamespace(lanes=None, cold=types.SimpleNamespace(share=sh), _cursor=types.SimpleNamespace(round=6))
    assert me._not_now(rt_, 90, 1, False).startswith("cold share active")
    rt_._cursor.round = 7
    assert me._not_now(rt_, 90, 1, False) is None


def test_the_rank_that_reads_ahead_asks_for_the_pass_it_is_in(monkeypatch):
    from flliper.srt.formhp_worker_forward import FormhpPeerRuntime

    sh, me = _board(), object.__new__(FormhpPeerRuntime)
    me._early_prev, me._early, cold = (7, 2), "stager", types.SimpleNamespace(share=sh, card=1)
    assert me._early_ready(cold, 7, 3)
    sh.deal(7, False)
    assert not me._early_ready(cold, 7, 3)


def test_the_name_and_the_default():
    from flliper.srt import formhp_pf2b_switches as SW
    from flliper.srt.environ import envs

    assert PC.PASS_ENV in SW.NAMES and envs.FLLIPER_FORMHP_PEER_COLD_PASS.get() == "auto"


assert pr is not None
