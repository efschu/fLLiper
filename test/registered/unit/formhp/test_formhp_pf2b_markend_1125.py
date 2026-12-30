# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-markend-1125 (229b): a stage pass of a layer-bound episode ENDS at the request's next second-track position.

A stage pass carries no second track ("turn-anchor tracks (pdflip_turn_tracks) are not carried by a stage pass"); the pass that held such a
position ended the episode -- for the generation prompt's fork that is every request's last pass, the tail of 192-1806 rows today's path ran
behind every episode (Z1D31: "the request's tail (192 rows ...) goes today's way").
 no: the pass ends AT the position, the state that comes home there is the snapshot. CPU only, plain pytest, never -n."""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

TOK = 7


def _req(n=1000, turns=(0, 200, 996)):
    ids = [1] * n
    for i in turns:
        ids[i] = TOK
    return types.SimpleNamespace(origin_input_ids=ids, rid="r")


def test_229b_the_marks_of_a_request_follow_from_its_ids_alone(monkeypatch):
    from flliper.srt.pdflip import turn_anchor as TA

    monkeypatch.setattr(TA, "d_mode", lambda: False)
    monkeypatch.setattr(TA, "gen_fork_armed", lambda: True)
    monkeypatch.setattr(TA, "sys_grid_armed", lambda: False)
    monkeypatch.setattr(TA, "req_head_pos", lambda req, tok, page: [448, 192])
    monkeypatch.setattr(TA, "req_close_pos", lambda req, tok, page: 128)
    r = _req()
    # the generation prompt's fork: the last turn start among the final ids (996) on the page grid; the turn anchor: the turn start before it (200)
    assert TA.req_gen_pos(r, TOK, 64) == 960 and TA.req_anchor_pos(r, TOK, 64) == 192
    assert TA.static_marks(r, TOK, 64) == [128, 192, 448, 960]                    # sorted, the double (192) once
    assert TA.static_marks(r, None, 64) == []                                     # the switch off: nothing
    monkeypatch.setattr(TA, "gen_fork_armed", lambda: False)
    monkeypatch.setattr(TA, "d_mode", lambda: True)                               # group D: no head / sys-grid tracks (their positions are P's)
    assert TA.static_marks(r, TOK, 64) == [128, 192]


@pytest.fixture()
def EX(monkeypatch):
    from flliper.srt import formhp_pf2b_exec as ex
    from flliper.srt.pdflip import turn_anchor as TA

    monkeypatch.delenv(ex.MARK_END_ENV, raising=False)
    monkeypatch.delenv(ex.MARK_MIN_ROWS_ENV, raising=False)
    monkeypatch.setattr(TA, "armed", lambda sa=None: TOK)
    monkeypatch.setattr(TA, "static_marks", lambda req, tok, page: [192, 960])
    ex.MARK_STATS.update(ended_at_mark=0, tail_kept=0)
    old = dict(ex._EX)
    yield ex
    ex._EX.clear()
    ex._EX.update(old)


def _sched(req, extra=True):
    return types.SimpleNamespace(chunked_req=req, waiting_queue=[], page_size=64,
                                 server_args=types.SimpleNamespace(enable_mamba_extra_buffer=lambda: extra))


def test_229b_the_rows_to_the_next_mark_ahead(EX, monkeypatch):
    r = _req()
    s = _sched(r)
    assert EX.next_mark_rows(900, s) == 92            # the pass starts at 100: the turn anchor at 192
    assert EX.next_mark_rows(808, s) == 768           # it starts AT 192: that mark lies behind, the next is the fork at 960
    assert EX.next_mark_rows(300, s) == 260           # at 700: the fork
    assert EX.next_mark_rows(40, s) is None           # at 960 and behind: nothing ahead
    assert EX.next_mark_rows(None, s) is None and EX.next_mark_rows(0, s) is None
    assert EX.next_mark_rows(300, _sched(r, extra=False)) is None                 # no extra_buffer tracks: no second tracks at all
    assert EX.next_mark_rows(300, types.SimpleNamespace(chunked_req=None, waiting_queue=[])) is None
    monkeypatch.setenv(EX.MARK_END_ENV, "0")
    assert EX.next_mark_rows(300, s) is None
    # the first WAITING request when none is chunked
    monkeypatch.delenv(EX.MARK_END_ENV, raising=False)
    s2 = types.SimpleNamespace(chunked_req=None, waiting_queue=[r], page_size=64, server_args=s.server_args)
    assert EX.next_mark_rows(300, s2) == 260


def _seam(EX, monkeypatch, calls):
    from flliper.srt import formhp_pf2b_hostroom as HR

    monkeypatch.setattr(HR, "live_width", lambda: 2048)
    monkeypatch.setattr(HR, "pieces_for_rest", lambda pieces, rem: pieces)

    def host_rows(decided, first_rem, cap, alone, pieces=1, rest_ok=False, wide_rows_max=None):
        calls.append((int(first_rem), bool(rest_ok)))
        rem = int(first_rem)
        wide = pieces * 16384
        return rem if (rest_ok and rem <= wide) else (min(wide, rem - (0 if rest_ok else 1)) // 2048) * 2048

    monkeypatch.setattr(HR, "episode_pass_rows", host_rows)
    monkeypatch.setattr(EX, "_pass_pipeline", lambda: (5, False))
    monkeypatch.setattr(EX, "_sched_alone", lambda s: True)
    monkeypatch.setattr(EX, "_wide_rows_max", lambda want: None)
    monkeypatch.setattr(EX, "_wide_want", lambda *a: 0)
    monkeypatch.setattr(EX, "_wide_call_guard", lambda rows: None)


def test_229b_the_pass_that_reaches_the_mark_takes_exactly_the_rows_up_to_it(EX, monkeypatch):
    calls = []
    _seam(EX, monkeypatch, calls)
    r = types.SimpleNamespace(origin_input_ids=[1] * 206478, rid="r")
    from flliper.srt.pdflip import turn_anchor as TA

    monkeypatch.setattr(TA, "static_marks", lambda req, tok, page: [206400])
    s = _sched(r)
    # 206k: 81920 + 81920 as before (the fork is beyond the pass's reach), then the pass that reaches it: 38464 rows = 18 blocks + 1600
    assert EX.episode_pass_rows(12864, 206478 - 4096, s, 16384) == 81920
    assert EX.episode_pass_rows(12864, 206478 - 86016, s, 16384) == 81920
    assert EX.episode_pass_rows(12864, 206478 - 167936, s, 16384) == 206400 - 167936 == 38464
    assert calls == [(202304, True), (120384, True), (38464, True)] and EX.MARK_STATS["ended_at_mark"] == 1
    # the host seam answers with MORE than the rows to the mark (today's decided width in an unmeasured boot): never across the mark
    from flliper.srt import formhp_pf2b_hostroom as HR

    monkeypatch.setattr(HR, "episode_pass_rows", lambda decided, first_rem, cap, alone, **kw: int(decided))
    assert EX.episode_pass_rows(4096, 206478 - 204800, s, 16384) == 1600
    # no mark ahead (the tail behind the fork) / the switch off: the seam of before, the request's rest and ``rest_ok`` as they were
    calls.clear()
    monkeypatch.setattr(HR, "episode_pass_rows", lambda decided, first_rem, cap, alone, pieces=1, rest_ok=False, wide_rows_max=None:
                        calls.append((int(first_rem), bool(rest_ok))) or 64)
    assert EX.episode_pass_rows(4096, 78, s, 16384) == 64 and calls == [(78, False)]
    monkeypatch.setenv(EX.MARK_END_ENV, "0")
    assert EX.episode_pass_rows(4096, 206478 - 167936, s, 16384) == 64 and calls[-1] == (38542, False)


def test_229b_the_episode_does_not_end_in_front_of_a_stage_pass_up_to_the_mark(EX, monkeypatch):
    ended = []
    run = types.SimpleNamespace(phase="ready", lb_sender=object(), went=True, episode=6)
    EX._EX["ex"] = types.SimpleNamespace(run=run, end_for_today=lambda r, why: ended.append(why))
    monkeypatch.setattr(EX, "_sched_alone", lambda s: True)
    monkeypatch.setattr(EX, "_pass_pipeline", lambda: (5, False))
    r = types.SimpleNamespace(origin_input_ids=[1] * 72066, rid="r")
    from flliper.srt.pdflip import turn_anchor as TA

    monkeypatch.setattr(TA, "static_marks", lambda req, tok, page: [72000])
    s = _sched(r)
    # Z1D31: the rest of 386 rows (within the scheduler's chunk) -- the fork lies 320 rows ahead: a stage pass up to it comes first
    assert EX.end_before_room(386, s, 16384) is False and not ended and EX.MARK_STATS["tail_kept"] == 1
    # behind the fork (66 rows, nothing ahead): the tail goes today's way, as before
    assert EX.end_before_room(66, s, 16384) is True and len(ended) == 1 and "goes today's way" in ended[0]
    # a mark only a few rows ahead: not worth a pass through five cards -- today's way (the minimum is a setting)
    ended.clear()
    monkeypatch.setattr(TA, "static_marks", lambda req, tok, page: [71808])
    assert EX.end_before_room(386, s, 16384) is True and len(ended) == 1          # 128 rows < 256
    ended.clear()
    monkeypatch.setenv(EX.MARK_MIN_ROWS_ENV, "64")
    assert EX.end_before_room(386, s, 16384) is False and not ended


# ------------------------------------------------------------------------------------------- (455) formhp-pf2b-branchend-1201
# METAL Z1E83 01.12.: the SAME 523 695-token prompt sent again after a 1-Mio. request had taken its KV off the card.
# "PF2B-RUNNER plan episode: verdict=stages ... prefix0=69120", "PDFLIP BRANCH-ANCHOR TRACK n=1 ... step=[69120,314880) at=73216 main=314880
# state=slot", "PF2B-RUN episode=12 END reason=break: turn-anchor tracks (pdflip_turn_tracks) are not carried by a stage pass phase=ready went=0
# passes=0", "WIDE-REFUSED rows=245760 cap=16384 requests=1 aborted" -- HTTP 503 after 19.9 s.
A3_N, A3_PREFIX, A3_BRANCH, A3_FORK = 523695, 69120, 73216, 523648


def _a3(branch=A3_BRANCH):
    return types.SimpleNamespace(origin_input_ids=[1] * A3_N, rid="a3", mamba_branching_seqlen=branch)


def test_455_metal_the_branch_point_of_the_match_is_the_next_mark(EX, monkeypatch):
    from flliper.srt.pdflip import turn_anchor as TA

    monkeypatch.delenv(EX.BRANCH_END_ENV, raising=False)
    monkeypatch.setattr(TA, "static_marks", lambda req, tok, page: [A3_FORK])
    EX.BRANCH_STATS["seen"] = 0
    r = _a3()
    s = _sched(r)
    assert EX.next_mark_rows(A3_N - A3_PREFIX, s) == A3_BRANCH - A3_PREFIX == 4096, "the first pass ran across the branch point: the 503 of the metal"
    assert EX.BRANCH_STATS["seen"] == 1
    # the pass starts AT the branch point (the pass before ended there): it lies behind, the generation prompt's fork is the next mark
    assert EX.next_mark_rows(A3_N - A3_BRANCH, s) == A3_FORK - A3_BRANCH
    # the nearest position wins, whichever kind it is
    monkeypatch.setattr(TA, "static_marks", lambda req, tok, page: [70400, A3_FORK])
    assert EX.next_mark_rows(A3_N - A3_PREFIX, s) == 70400 - A3_PREFIX
    # a waiting request (none chunked): the match of the scheduler's last pass is read from it the same way
    monkeypatch.setattr(TA, "static_marks", lambda req, tok, page: [A3_FORK])
    s2 = types.SimpleNamespace(chunked_req=None, waiting_queue=[r], page_size=64, server_args=s.server_args)
    assert EX.next_mark_rows(A3_N - A3_PREFIX, s2) == 4096


def test_455_the_branch_point_needs_no_turn_token_and_only_counts_where_a_track_can_stand(EX, monkeypatch):
    from flliper.srt.pdflip import turn_anchor as TA

    monkeypatch.delenv(EX.BRANCH_END_ENV, raising=False)
    monkeypatch.setattr(TA, "armed", lambda sa=None: None)             # Form B's branch track runs without the token (turn_anchor.branch_armed)
    s = _sched(_a3())
    assert EX.next_mark_rows(A3_N - A3_PREFIX, s) == 4096
    for off_grid_or_outside in (A3_BRANCH + 1, A3_PREFIX, A3_PREFIX - 64, A3_N, A3_N + 64, None, "x"):
        assert EX.next_mark_rows(A3_N - A3_PREFIX, _sched(_a3(off_grid_or_outside))) is None, off_grid_or_outside
    assert EX.next_mark_rows(A3_N - A3_PREFIX, _sched(_a3(), extra=False)) is None, "no extra_buffer tracks: no second tracks at all"
    # a request object without the field (an older caller): the static marks alone
    bare = types.SimpleNamespace(origin_input_ids=[1] * A3_N, rid="bare")
    assert EX.next_mark_rows(A3_N - A3_PREFIX, _sched(bare)) is None


def test_455_mutant_the_switch_off_is_the_metal_again(EX, monkeypatch):
    from flliper.srt.pdflip import turn_anchor as TA

    monkeypatch.setattr(TA, "static_marks", lambda req, tok, page: [A3_FORK])
    s = _sched(_a3())
    monkeypatch.setenv(EX.BRANCH_END_ENV, "0")
    assert EX.next_mark_rows(A3_N - A3_PREFIX, s) == A3_FORK - A3_PREFIX, "the fork far behind the pass's reach: the first wide pass crosses the branch point"
    monkeypatch.setenv(EX.MARK_END_ENV, "0")
    assert EX.next_mark_rows(A3_N - A3_PREFIX, s) is None


def test_455_the_seam_cuts_the_first_pass_at_the_branch_point_and_the_passes_behind_are_wide_again(EX, monkeypatch):
    calls = []
    _seam(EX, monkeypatch, calls)
    from flliper.srt.pdflip import turn_anchor as TA

    monkeypatch.delenv(EX.BRANCH_END_ENV, raising=False)
    monkeypatch.setattr(TA, "static_marks", lambda req, tok, page: [A3_FORK])
    s = _sched(_a3())
    # the metal's first pass: 4096 rows, up to the branch point -- not the 245 760 rows that held it
    assert EX.episode_pass_rows(12864, A3_N - A3_PREFIX, s, 16384) == 4096
    assert calls == [(4096, True)] and EX.MARK_STATS["ended_at_mark"] == 1
    # behind it: five pieces a pass as before (the fork is beyond the pass's reach)
    assert EX.episode_pass_rows(12864, A3_N - A3_BRANCH, s, 16384) == 81920
    assert calls[-1] == (A3_FORK - A3_BRANCH, True)
    # the step [69120, 73216) carries no second track: the branch point is its END (turn_anchor.step_target is strict)
    assert TA.step_target(A3_PREFIX, A3_BRANCH, A3_BRANCH, 64, A3_BRANCH) is None
    assert TA.step_target(A3_PREFIX, 314880, A3_BRANCH, 64, 314880) == A3_BRANCH, "the metal's step: the second track inside the wide pass"


def test_221e_the_refusal_for_unlent_v100_rooms_names_where_the_rooms_stood(monkeypatch):
    """Z1D32 (c5a23000d2): "the V100 rooms were not lent within 4 forwards", "PEER-ROOM tier=4 seq=33 aborted before the LEND ... 0 victim(s)
    none moved" -- no line said in which state the request stood or why its victim job was never planned."""
    from flliper.srt import formhp_pf2b_exec as ex
    from flliper.srt import formhp_vram_haus as VH

    class Drv:
        def start(self, card, kept, mib):
            return None

    d = Drv()
    d._peer_room_req = {4: {"state": "want-out", "job": -1, "victims": {}}, 5: {"state": "out-launched", "job": 17, "victims": {(8, 3): 3}}}
    d.prewait_stats = {"plans": 9, "peer_behind_5090": 6, "peer_out_wait_hold": 1}
    d._peer_room_stats = {"out_launched": 1}
    d.job = None
    monkeypatch.setattr(VH.BOSS, "_peer_room", {3: {"state": "out"}, 4: {"state": "out"}}, raising=False)
    monkeypatch.setattr(VH.BOSS, "peer_room_starter", d.start, raising=False)
    note = ex._v100_room_note()
    # (221g) "moved" = the moves a job launched (the request's book), "tail" = the experts still in the tail on the live tables ("?" here: no tables)
    assert "household book {3: 'out', 4: 'out'}" in note and "tier 4: want-out job=-1 moved=0 tail=?" in note and "tier 5: out-launched job=17 moved=1 tail=?" in note
    import numpy as _np

    d.executor = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=_np.array([[4, 4, 0, 4]]), slot_of=_np.array([[0, 1, 0, 2]])))
    d._peer_room_req[4]["kept"] = {0: 1}                             # layer 0 keeps one row: the experts in slots 1 and 2 are the tail
    assert "tier 4: want-out job=-1 moved=0 tail=2" in ex._v100_room_note()
    assert "peer_behind_5090=6" in note and "peer_out_wait_hold=1" in note and "room_out_launched=1" in note and "plans=" not in note
    monkeypatch.setattr(VH.BOSS, "peer_room_starter", None, raising=False)
    assert "cascade request(s): -" in ex._v100_room_note()          # no driver: the book alone, nothing raised
