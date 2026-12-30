# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-backahead-1126 (273) / formhp-pf2b-seamready2-1126 (274): two waits of an episode that were nobody's physics.

(273) Z1D64 (470320cf92): "SWITCH back ... back_ms=2396-2637 [3080<->3080 309-488 | RAM 0.0 | ring 1406-1917]", "BACK(episode end)
card=rank1 rows=3122 mib=8232.4 wall_ms=1651.3 gib_s=4.87" -- the put-back read its 6170 records out of the form file while it ran; the
placement's fill, read ahead, ran at 6.3-9.8 GiB/s a card. The executor starts those reads behind the 5090's last piece of the last stage pass.
(274) same boot: the grant of the 5090's region came with the room's TOP-UP, the READY fell into the forward, the first stage pass
was one block: 17.8 s / 13.5 s for an episode of 11.0-11.9 s. CPU only, plain pytest, never -n."""
from __future__ import annotations

import inspect
import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402


def _run(width=2048, last=True, keep=((1, 2), (1, 3)), out=True):
    calls = []

    def back_ahead(unkeep=()):
        calls.append(frozenset(unkeep))
        return 6170, 700, 5470

    sw = types.SimpleNamespace(out=out, back_ahead=back_ahead)
    return types.SimpleNamespace(episode=11, passes=types.SimpleNamespace(width=width), swap=sw, _last_pass=last, _lb_ring_keep=frozenset(keep)), calls


def test_273_the_last_stage_pass_is_the_one_that_leaves_less_than_a_block(monkeypatch):
    run, _ = _run()
    one = [types.SimpleNamespace(rows=63680)]
    monkeypatch.setitem(EX._EX, "seam_rem", 63736)                  # Z1D61 episode 11: 63 680 rows of a rest of 63 736 -- 56 stay, the tail
    assert EX._last_stage_pass(run, one, 63680) is True
    monkeypatch.setitem(EX._EX, "seam_rem", 202382)                 # 206k: the first pass of three
    assert EX._last_stage_pass(run, one, 81920) is False
    monkeypatch.setitem(EX._EX, "seam_rem", 38542)                  # ... its third: 38 528 rows, 14 stay
    assert EX._last_stage_pass(run, one, 38528) is True
    assert EX._last_stage_pass(run, one, 26624) is False, "a pass cut behind the seam leaves more than a block: not the last"
    assert EX._last_stage_pass(run, one + one, 38528) is False, "two requests: not decided here"
    monkeypatch.setitem(EX._EX, "seam_rem", None)
    assert EX._last_stage_pass(run, one, 38528) is False            # unknown
    monkeypatch.setitem(EX._EX, "seam_rem", 38542)
    run.passes.width = 0
    assert EX._last_stage_pass(run, one, 38528) is False


def test_273_the_read_ahead_starts_once_behind_the_last_piece_and_names_itself(monkeypatch, caplog):
    monkeypatch.delenv(EX.BACK_AHEAD_ENV, raising=False)
    run, calls = _run()
    n0 = dict(EX.BACK_AHEAD_STATS)
    with caplog.at_level(logging.INFO):
        assert EX._lb_back_ahead(run) == 5470
        assert EX._lb_back_ahead(run) == 0, "once per episode"
    assert calls == [frozenset({(1, 2), (1, 3)})], "the episode's keys leave the ring's keep with it"
    assert run._back_ahead == (6170, 700, 5470)
    said = [r.getMessage() for r in caplog.records if "BACK ahead" in r.getMessage()]
    assert len(said) == 1 and "6170 record(s)" in said[0] and "700 lie in it" in said[0] and "5470 read(s) started" in said[0]
    assert EX.BACK_AHEAD_STATS["episodes"] == n0["episodes"] + 1 and EX.BACK_AHEAD_STATS["started"] == n0["started"] + 5470
    # not the last pass / the switch off / no rows out / another swap kind / a swap that raises: nothing, never an error
    for kw in (dict(last=False), dict(out=False)):
        r2, c2 = _run(**kw)
        assert EX._lb_back_ahead(r2) == 0 and c2 == []
    r3, c3 = _run()
    monkeypatch.setenv(EX.BACK_AHEAD_ENV, "0")
    assert EX._lb_back_ahead(r3) == 0 and c3 == []
    monkeypatch.delenv(EX.BACK_AHEAD_ENV)
    r4, _ = _run()
    r4.swap = types.SimpleNamespace(out=True)                        # the multi-sender swap: no back_ahead
    assert EX._lb_back_ahead(r4) == 0
    r5, _ = _run()
    r5.swap.back_ahead = lambda unkeep=(): (_ for _ in ()).throw(RuntimeError("ring gone"))
    assert EX._lb_back_ahead(r5) == 0


def test_273_the_runner_asks_behind_the_5090s_last_piece_and_the_seam_notes_the_rest():
    src = inspect.getsource(EX._PassRunner._execute)
    i = src.index("ahead = self._host_layerwise(piece)")
    j = src.index("_lb_back_ahead(self.run)", i)
    k = src.index("with beside(", i)
    assert i < j < k, "behind the piece's layers, before its hand-over"
    assert "k_piece == len(pieces) - 1" in src[i:j]
    seam = inspect.getsource(EX.episode_pass_rows)
    assert '_EX["seam_rem"] = int(first_rem)' in seam
    assert seam.index('_EX["seam_rem"] = None') < seam.index("_alias_hold_in_seam()"), "(273b) a seam without a READY episode leaves no rest of an older one"
    sp = inspect.getsource(EX.HostPassExecutor._stage_pass) if hasattr(EX, "HostPassExecutor") else open(EX.__file__, encoding="utf-8").read()
    assert "run._last_pass = _last_stage_pass(run, reqs, rows_pass)" in sp


def test_274_the_ready_is_asked_again_behind_the_rooms_top_up():
    from flliper.srt import formhp_scheduler_hooks as SH

    src = open(SH.__file__, encoding="utf-8").read()
    a = src.index("chunked_prefill_size = _room_converge(self, fit, chunked_prefill_size, _rem, _dec, _n_long, _first_rem, _more)")
    b = src.index("formhp-pf2b-seamready2-1126 (274)", a)
    c = src.index("if _pf2b_x0.ready_before_room(_first_rem, self):", b)
    d = src.index("fit.room(chunked_prefill_size, _rem,", c)
    e = src.index("_after_room(self, fit)", d)
    f = src.index("# formhp-passhold-1106", a)
    assert a < b < c < d < e < f, "behind the top-up: READY, then the room decided again as the episode's -- before the pass's width is final"
    assert src.count("_pf2b_x0.ready_before_room(_first_rem, self)") == 3      # in front of the room, behind its decision ((124c)), behind its top-up


def test_275_the_give_backs_empty_cache_is_measured_and_its_refusal_named_apart_from_the_holds(monkeypatch):
    """Every episode of 26.11. on both V100: "GIVE-BACK step failed (AcceleratorError: CUDA error: invalid argument ...) -- the pool is paused all
    the same" -- 477 times, and the line could not tell an empty_cache the driver refused from a hold that failed."""
    import torch

    from flliper.srt import formhp_pf2b_compute_1cat as C1

    lines = []
    monkeypatch.setattr(C1, "log", lines.append)
    monkeypatch.setitem(C1.BootStage.EMPTY_CACHE_STATS, "calls", 0)
    monkeypatch.setitem(C1.BootStage.EMPTY_CACHE_STATS, "refused", 0)
    monkeypatch.setitem(C1.BootStage.EMPTY_CACHE_STATS, "freed_mib", 0.0)
    monkeypatch.setitem(C1.BootStage.EMPTY_CACHE_STATS, "left_mib", 0.0)
    res = iter([900 << 20, 700 << 20] * 40)                         # reserved before / after every call: 200 MiB went back
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: next(res))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: 640 << 20)

    def refused():
        raise RuntimeError("CUDA error: invalid argument\nSearch for `cudaErrorInvalidValue' in ...")

    monkeypatch.setattr(torch.cuda, "empty_cache", refused)
    bs = C1.BootStage.__new__(C1.BootStage)
    bs.stage = types.SimpleNamespace(dev="cuda:0", spec=types.SimpleNamespace(rank=3))
    for _ in range(33):
        bs._empty_cache_measured()                                 # never raises
    S = C1.BootStage.EMPTY_CACHE_STATS
    assert (S["calls"], S["refused"]) == (33, 33) and S["freed_mib"] == 33 * 200.0 and S["left_mib"] == 60.0
    assert len(lines) == 2, "named at the first and at the 32nd refusal, counted always"
    assert "empty_cache REFUSED rank=3" in lines[0] and "CUDA error: invalid argument" in lines[0] and "handed 200 MiB back" in lines[0]
    assert "60 MiB stay cached" in lines[0] and "#1 of 1" in lines[0] and "#32 of 32" in lines[1]
    assert "cudaErrorInvalidValue" not in lines[0], "the first line of the driver's text only"
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)   # a call that works: counted, not named
    bs._empty_cache_measured()
    assert (S["calls"], S["refused"]) == (34, 33) and len(lines) == 2
    src = inspect.getsource(C1.BootStage.give_back)
    assert "empty_cache refused" in src and "self._free_episode_buffers()" in src
    assert "torch.cuda.empty_cache()" not in inspect.getsource(C1.BootStage._free_episode_buffers)


def test_288_what_lies_in_the_5090s_pool_is_no_candidate_of_the_ring_but_a_layer_that_ever_left_stays_one(monkeypatch):
    """Z1D71: "the 5090 took 1881-1889 expert(s) of its own layers card -> card" and "(96) candidates=13228" in every five-card episode -- ring
    slots kept for records nobody asks for, while the fill and the put-back read 4-5k records from the NVMe each episode. (288b): in 12 of 12
    episodes "5090 pool: layer 14 leaves the pool (144 experts)" / "layer 20 ... (141 experts)" 1-2 s after the GO -- such a layer is streamed
    from the ring after all: its taken experts stay candidates from the first time it left."""
    import numpy as np

    from flliper.srt import formhp_pf2b_epbuf as EB
    from flliper.srt import formhp_pf2b_lbswap as LS
    from flliper.srt.formhp_placement import TIER_HOST

    monkeypatch.delenv(EX.RING_SKIP_TAKEN_ENV, raising=False)
    monkeypatch.setattr(LS, "POOL_DROPPED_EVER", {})
    T = np.full((4, 8), 1, dtype=np.uint8)            # every expert on a 3080 ...
    T[0, 0] = TIER_HOST                               # ... one at home on the 5090
    SL = np.zeros((4, 8), dtype=np.int32)
    T[2, 0:4] = TIER_HOST                             # the 5090's rows 0..3 of pool layer 2 carry its own experts 0..3 (written to a 3080)
    SL[2, 0:4] = np.arange(4)

    def take(l, e, row):
        return types.SimpleNamespace(layer=l, expert=e, card=1, row=0, pool_layer=2, pool_row=row, own_expert=row, home_card=1, home_layer=2, home_row=row)

    takes = [take(0, 1, 0), take(0, 2, 1), take(1, 5, 2), take(1, 6, 3)]
    pool = LS.HostPool(takes, 8, int(TIER_HOST), lambda: (T, SL))
    run = types.SimpleNamespace(swap=types.SimpleNamespace(host_pool=pool, host_taken=list(takes)))
    T2, n = EX._ring_table_taken(run, T)
    assert n == 4 and T2 is not T and int(T[0, 1]) == 1, "a copy: the live table is not touched"
    cand = EB.ring_candidates(T2, [0, 1], [TIER_HOST])
    assert len(cand) == 16 - 1 - 4 and (0, 1) not in cand and (1, 5) not in cand and (1, 4) in cand
    assert len(EB.ring_candidates(T, [0, 1], [TIER_HOST])) == 15                  # before: every expert that is not at home
    # ONE taken expert leaves the pool ((216b) forget): a candidate again at the next count, the rest of its layer stays marked
    pool.forget([takes[1]], "test")
    T3, n3 = EX._ring_table_taken(run, T)
    assert n3 == 3 and (0, 2) in EB.ring_candidates(T3, [0, 1], [TIER_HOST]) and (0, 1) not in EB.ring_candidates(T3, [0, 1], [TIER_HOST])
    # a layer leaves the pool as a WHOLE (a room lend took one of its rows): candidates again NOW and in every later episode of the boot
    T[2, 2] = 5                                       # the row's own expert was discarded
    assert pool.live(1) is False and LS.POOL_DROPPED_EVER == {1: 1}
    T4, n4 = EX._ring_table_taken(run, T)
    assert n4 == 1 and {(1, 5), (1, 6)} <= set(EB.ring_candidates(T4, [0, 1], [TIER_HOST]))
    T[2, 2] = TIER_HOST
    pool2 = LS.HostPool(takes, 8, int(TIER_HOST), lambda: (T, SL))                # the next episode: the same takes, a fresh pool
    run2 = types.SimpleNamespace(swap=types.SimpleNamespace(host_pool=pool2))
    T5, n5 = EX._ring_table_taken(run2, T)
    assert n5 == 2 and EX.RING_SKIP_TAKEN_STATS["risky_layers"] == 1, "layer 1 left once in this boot: its taken experts stay in the ring"
    assert {(1, 5), (1, 6)} <= set(EB.ring_candidates(T5, [0, 1], [TIER_HOST])) and (0, 1) not in EB.ring_candidates(T5, [0, 1], [TIER_HOST])
    # no pool / no swap / the switch: the table itself
    assert EX._ring_table_taken(types.SimpleNamespace(swap=types.SimpleNamespace(host_pool=None)), T) == (T, 0)
    assert EX._ring_table_taken(types.SimpleNamespace(), T) == (T, 0)
    monkeypatch.setenv(EX.RING_SKIP_TAKEN_ENV, "0")
    assert EX._ring_table_taken(run2, T) == (T, 0)
    monkeypatch.delenv(EX.RING_SKIP_TAKEN_ENV)
    assert EX._ring_table_taken(types.SimpleNamespace(swap=types.SimpleNamespace(host_pool=types.SimpleNamespace(table=object()))), T) == (T, 0), "never raises"
    src = inspect.getsource(EX)
    i = src.index("_T, _n_taken = _ring_table_taken(run, _T)         # (288) what the 5090 took")
    assert i < src.index("keys, dropped = _eb2.ring_take_over(store, _T, lays, _mar, skip_layers=skip)")
    j = src.index("_T, _n_taken = _ring_table_taken(run, _T)         # (288) as at the READY")
    assert j < src.index("keys = _eb2.ring_take_more(store, _T, lays, _mar, skip_layers=skip)")
