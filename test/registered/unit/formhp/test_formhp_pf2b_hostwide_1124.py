# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-hostwide-1124 (104): the 5090 computes several 2048-row blocks of one request in ONE call per layer; the hand-over cuts the wide stream
back into its blocks. Z1C16 / Z1C19: the 5090's 30 layers over a 16k pass were 240 calls, each issued by the scheduler thread in about the time the
card needed for it. CPU only: the call list, the arithmetic of a row-wise toy stage, the capture's split, the room's priced rows."""
from __future__ import annotations

import types
from types import SimpleNamespace

import pytest
import torch

from flliper.srt import formhp_pf2b_exec as EX
from flliper.srt import formhp_pf2b_hostroom as HR
from flliper.srt.formhp_pf2b_program import ReqSeg

W = 4


def _blk(seq, req, pos0, n, pad=0):
    segs = [ReqSeg(req=req, start=0, length=n, prefix=pos0, pos0=pos0)]
    if pad:
        segs.append(ReqSeg(req=-1, start=n, length=pad, prefix=0, pos0=0))
    return SimpleNamespace(seq=seq, rows=n + pad, segs=tuple(segs))


def test_consecutive_blocks_of_one_request_become_one_call():
    blocks = [_blk(10, 0, 100, W), _blk(11, 0, 104, W), _blk(12, 0, 108, W), _blk(13, 0, 112, 2, pad=2)]
    calls = EX.wide_calls(blocks, 4)
    assert len(calls) == 1
    wb, parts = calls[0]
    assert wb.seq == -11 and wb.rows == 14 and len(wb.segs) == 1 and (wb.segs[0].pos0, wb.segs[0].prefix, wb.segs[0].length, wb.segs[0].start) == (100, 100, 14, 0)
    assert [(b.seq, o, n) for b, o, n in parts] == [(10, 0, 4), (11, 4, 4), (12, 8, 4), (13, 12, 2)] and wb.parts == [(10, 0, 4), (11, 4, 4), (12, 8, 4), (13, 12, 2)]
    # the setting bounds a call; 1 = block by block
    assert [w.rows for w, _p in EX.wide_calls(blocks, 2)] == [8, 6] and [w.seq for w, _p in EX.wide_calls(blocks, 2)] == [-11, -13]
    assert [(w.seq, p) for w, p in EX.wide_calls(blocks, 1)] == [(10, None), (11, None), (12, None), (13, None)]
    assert [w.rows for w, _p in EX.wide_calls(blocks, 3)] == [12, 4] and EX.wide_calls(blocks, 3)[1][1] is None      # a run of one stays the block itself


def test_what_is_not_one_requests_consecutive_rows_stays_block_by_block():
    two = SimpleNamespace(seq=21, rows=W, segs=(ReqSeg(req=0, start=0, length=2, prefix=4, pos0=4), ReqSeg(req=1, start=2, length=2, prefix=0, pos0=0)))
    blocks = [_blk(20, 0, 0, W), two, _blk(22, 1, 2, W), _blk(23, 1, 6, W), _blk(24, 2, 0, W), _blk(25, 2, 9, W), SimpleNamespace(seq=26, rows=W)]
    calls = EX.wide_calls(blocks, 4)
    assert [(w.seq, None if p is None else [b.seq for b, _o, _n in p]) for w, p in calls] == [
        (20, None), (21, None), (-23, [22, 23]), (24, None), (25, None), (26, None)]      # another request / a gap in the positions / a toy block: alone
    padded = [_blk(30, 0, 0, 2, pad=2), _blk(31, 0, 2, W)]                                 # nothing follows a padded block in the same call
    assert [w.seq for w, _p in EX.wide_calls(padded, 4)] == [30, 31]


def _runner(blocks, stage, wide=4, monkeypatch=None):
    ns = SimpleNamespace(pb=SimpleNamespace(blocks=blocks, pass_no=1), run=SimpleNamespace(clock={}, lb_sender=object()), segs=[("5090", 0, 3), ("3080a", 3, 4)],
                         stage_fn=stage, mr=None, fb=None, wide_any=True, pad_in=0, n=2, order=SimpleNamespace(width=W))
    ns._remote = lambda si: si > 0
    for name in ("_host_layerwise", "_layerwise_applies", "_host_wide"):
        setattr(ns, name, types.MethodType(getattr(EX._PassRunner, name), ns))
    return ns


def test_the_wide_stream_is_cut_back_into_its_blocks_with_the_same_values(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_PLE_LAYERS", "")
    calls = []

    def stage(mr, fb, blk, l0, l1, x, first, pr):
        """A row-wise toy: the first layer makes the rows' positions, every layer adds its number -- the same per row whatever the call's width."""
        real = [s for s in blk.segs if int(s.req) >= 0]
        n = sum(int(s.length) for s in real)
        calls.append((int(blk.seq), l0, n))
        if first:
            x = torch.cat([torch.arange(s.pos0, s.pos0 + s.length, dtype=torch.float32) for s in real]).reshape(n, 1).repeat(1, 2)
        y = x[:n] + float(l0 + 1)
        if int(blk.rows) > n:
            y = torch.cat([y, torch.zeros(int(blk.rows) - n, 2)])
        return y

    blocks = [_blk(10, 0, 100, W), _blk(11, 0, 104, W), _blk(12, 0, 108, W), _blk(13, 0, 112, 2, pad=2)]
    monkeypatch.setenv(HR.HOST_WIDE_ENV, "1")
    ref = _runner(blocks, stage)._host_layerwise()
    n_ref = len(calls)
    calls.clear()
    monkeypatch.setenv(HR.HOST_WIDE_ENV, "4")
    # (117) before this boot measured a block the calls stay one block wide (the room is today's ask); wide from the measurement on
    monkeypatch.setattr(HR, "measured", lambda: None)
    assert HR.host_wide_now() == 1
    _runner(blocks, stage)._host_layerwise()
    assert len(calls) == n_ref
    calls.clear()
    monkeypatch.setattr(HR, "measured", lambda: (2048, 1 << 30, 1 << 29))
    assert HR.host_wide_now() == 4
    # (117b) an episode keeps the calls its READY fixed: the boot's first episode stays one block a call although its first pass measured
    monkeypatch.setattr(HR, "on", lambda: True)
    monkeypatch.setattr(HR, "measured", lambda: None)
    HR.episode_ready(7, W, True)
    monkeypatch.setattr(HR, "measured", lambda: (2048, 1 << 30, 1 << 29))
    assert HR.host_wide_now() == 1
    HR.episode_end(7)
    HR.episode_ready(8, W, True)                       # the next episode's READY finds the measurement: wide
    assert HR.host_wide_now() == 4
    monkeypatch.setenv(HR.HOST_WIDE_ENV, "2")           # the switch may narrow a running episode, never widen it
    assert HR.host_wide_now() == 2
    monkeypatch.setenv(HR.HOST_WIDE_ENV, "8")
    assert HR.host_wide_now() == 4
    monkeypatch.setenv(HR.HOST_WIDE_ENV, "4")
    HR.episode_end(8)
    r = _runner(blocks, stage)
    got = r._host_layerwise()
    assert n_ref == 12 and len(calls) == 3 and [c[0] for c in calls] == [-11, -11, -11] and calls[0][2] == 14      # 3 layers x 1 call instead of x 4
    assert sorted(got) == sorted(ref) == [10, 11, 12, 13]
    for q in ref:
        assert torch.equal(got[q], ref[q]) and got[q].shape == (W, 2)
    assert float(got[13][2:].abs().sum()) == 0.0 and got[13][0, 0].item() == 112 + 6             # the padded block: its real rows, then zeros
    assert r.run.clock["lw_calls"] == 3 and r.run.clock["lw_blocks"] == 4
    # a toy stage without the flag sees the blocks as they are (the wide call is the real stage function's)
    r2 = _runner(blocks, stage)
    r2.wide_any = False
    calls.clear()
    r2._host_layerwise()
    assert len(calls) == 12


def test_a_wide_calls_capture_goes_to_the_blocks_it_covers(monkeypatch):
    from flliper.srt.models import qwen4_exp as Q

    monkeypatch.setattr(EX, "_aux_ids", lambda mr: [1])
    monkeypatch.setattr(Q, "dflash_completed_layer_capture", lambda h, hc, hs: h)
    pr = SimpleNamespace(mr=None, aux={}, aux_sink=None)
    wb = SimpleNamespace(seq=-11, rows=6, parts=[(10, 0, 4), (11, 4, 2)])
    with EX._aux_sink(pr, wb, 1, 2):
        Q.dflash_completed_layer_capture(torch.arange(12.0).reshape(6, 2), None, None)
    assert sorted(pr.aux[1]) == [10, 11] and pr.aux[1][10].shape == (4, 2) and pr.aux[1][11][0, 0].item() == 8.0
    put = []
    pr2 = SimpleNamespace(mr=None, aux={}, aux_sink=SimpleNamespace(put=lambda l, q, y: put.append((l, q, tuple(y.shape)))))
    with EX._aux_sink(pr2, wb, 1, 2):
        Q.dflash_completed_layer_capture(torch.zeros(6, 2), None, None)
    assert put == [(1, 10, (4, 2)), (1, 11, (2, 2))]
    with EX._aux_sink(pr, SimpleNamespace(seq=12, rows=3), 1, 2):                                # a block of its own: as before
        Q.dflash_completed_layer_capture(torch.zeros(3, 2), None, None)
    assert pr.aux[1][12].shape == (3, 2)
    with pytest.raises(EX.StageAbort, match="wide host call"):
        with EX._aux_sink(pr, wb, 1, 2):
            Q.dflash_completed_layer_capture(torch.zeros(5, 2), None, None)


def test_the_room_prices_the_widest_call(monkeypatch):
    HR.reset_for_tests()
    monkeypatch.delenv(HR.HOST_WIDE_ENV, raising=False)
    assert HR.host_wide() == 4
    monkeypatch.setenv(HR.HOST_WIDE_ENV, "x")
    assert HR.host_wide() == 4
    monkeypatch.setenv(HR.HOST_WIDE_ENV, "1")
    assert HR.host_wide() == 1
    HR.episode_ready(3, 2048, True)
    with HR.block_scope():
        assert HR.note_block(2048, 0, 1000 << 20, 800 << 20, pass_id=1)
    one = HR.need_bytes(16384)
    assert one is not None and one[1] == 2048                          # block by block: the episode's width is priced
    monkeypatch.setenv(HR.HOST_WIDE_ENV, "4")
    assert HR.need_bytes(16384)[1] == 2048                             # (117b) THIS episode's calls were fixed at its READY: not widened inside it
    HR.episode_end(3)
    HR.episode_ready(4, 2048, True)                                    # the next episode's READY finds the block measured and the setting 4
    four = HR.need_bytes(16384)
    assert four[1] == 8192 and four[0] > 3 * one[0]                    # before a wide call ran: proportional to the widest call
    with HR.block_scope():
        assert HR.note_block(8192, 0, 1900 << 20, 1500 << 20, pass_id=2)
    meas = HR.need_bytes(16384)
    assert meas[1] == 8192 and meas[0] < four[0]                       # once it ran: its measure
    HR.reset_for_tests()


def test_110_the_episodes_pass_pool_is_dropped_before_todays_next_pass(monkeypatch, caplog):
    """formhp-pf2b-poolback-1124 (110). Z1C27: "tried 352 MiB with 135 MiB free" one second after an episode's end -- the episode's pool held
    1356 MiB in wholly free segments of at most 264 MiB, today's next pass wanted one block of 352 MiB."""
    import logging

    from flliper.srt import formhp_pfpool as PP

    asked = []
    monkeypatch.setattr(PP, "kept_bytes", lambda: 3020 << 20)
    monkeypatch.setattr(PP, "kept_free_bytes", lambda: 1512 << 20)
    monkeypatch.setattr(PP, "request_drop", lambda want: asked.append(bool(want)))
    run = SimpleNamespace(went=True, lb_sender=object(), episode=4)
    with caplog.at_level(logging.INFO):
        EX._host_pool_back(run)
    assert asked == [True] and "3020 MiB reserved, 1512 MiB free" in caplog.text
    asked.clear()
    EX._host_pool_back(SimpleNamespace(went=False, lb_sender=object(), episode=5))        # an episode that never ran a pass: today's pool is untouched
    EX._host_pool_back(SimpleNamespace(went=True, lb_sender=None, episode=6))             # not layer-bound
    monkeypatch.setattr(PP, "kept_bytes", lambda: 0)
    EX._host_pool_back(run)                                                                # no kept pool
    assert asked == []


def test_116_the_attempt_names_how_long_it_stood_in_each_phase():
    run = EX.EpisodeRun.__new__(EX.EpisodeRun)
    run.phase = "plan"
    run.phase = "swap"
    run.phase = "swap"          # no change: no entry
    run.phase = "lend"
    log = run.__dict__["_phase_log"]
    assert [p_ for p_, _t in log] == ["plan", "swap", "lend"] and log[0][1] <= log[1][1] <= log[2][1]
    t9 = EX.time.monotonic() + 3600.0
    run.__dict__["_phase_log"] = [("plan", t9 - 2.25), ("swap", t9 - 1.75), ("lend", t9 - 0.25), ("ready", t9)]
    line = run.phase_timeline()
    assert line.startswith("plan 500 | swap 1500 | lend 250 | ready ") and run.phase == "lend"
    assert EX.EpisodeRun.__new__(EX.EpisodeRun).phase_timeline() == "-"


def test_118_an_abort_before_the_first_hand_over_still_names_the_passes_hand_links(caplog):
    """Z1C31: the pass ended inside the 5090's layer sweep, no hand sender existed, the stage cards stood in their waits for 90 s
    a card and the put-back failed."""
    import logging

    class _Wire:
        def __init__(self):
            self.cache, self.asked = {}, []

        def sender(self, kind, li, dst):
            self.asked.append((kind, int(li), int(dst)))
            return self.cache.setdefault((kind, int(li), "s"), object())

    pr = EX._PassRunner.__new__(EX._PassRunner)
    pr.wire, pr.n, pr.pad_in = _Wire(), 3, 0
    pr._remote = lambda si: si > 0                      # the 5090 first, two stage cards behind it
    pr._li = lambda si: si
    pr._rank = lambda si: {1: 2, 2: 1}[si]
    assert pr.prime_abort() == 1 and pr.wire.asked == [("hand", 1, 2)]      # the 5090 fills ONE link: the hand-over to the next card
    run = SimpleNamespace(wire=pr.wire, episode=7)
    pr.wire.cache.clear()
    with caplog.at_level(logging.INFO):
        EX._prime_abort(run, pr)
    assert "1 hand link(s) of the pass made sure of before the END (1 were not built yet" in caplog.text
    EX._prime_abort(run, None)                           # no runner (the pass never began): nothing, no raise
    EX._prime_abort(SimpleNamespace(wire=None, episode=8), pr)
    boom = EX._PassRunner.__new__(EX._PassRunner)        # a runner that cannot name its links: named, no raise
    with caplog.at_level(logging.INFO):
        EX._prime_abort(run, boom)
    assert "could not be made sure of" in caplog.text


def test_119_the_forward_in_which_the_episode_becomes_ready_takes_one_block_when_pieces_follow(monkeypatch, caplog):
    """Z1C30, PASS_PIECES=cards: "pass=90 rows=14400" (one piece, its own tail) and only then "pass=91 rows=28672 ... pieces=[8, 6]"."""
    import logging

    from flliper.srt import formhp_pf2b_auxpieces as AP

    stages = [SimpleNamespace(card="5090", l0=0, l1=30), SimpleNamespace(card="3080a", l0=30, l1=39), SimpleNamespace(card="3080b", l0=39, l1=48)]
    run = SimpleNamespace(phase="lendopen", swap=SimpleNamespace(place=lambda: None), plan=SimpleNamespace(width=2048, stages=stages), episode=3)
    monkeypatch.setitem(EX._EX, "ex", SimpleNamespace(run=run))
    monkeypatch.setattr(EX, "_sched_alone", lambda sched: True)
    monkeypatch.setattr(EX, "_dual_capture_active", lambda: False)
    monkeypatch.setattr(AP, "on", lambda: True)
    monkeypatch.setattr(HR, "live_width", lambda: 0)                    # no READY episode yet: the seam's first branch
    monkeypatch.delenv(EX.FIRST_SMALL_ENV, raising=False)
    monkeypatch.setenv(HR.PIECES_ENV, "cards")
    with caplog.at_level(logging.INFO):
        assert EX.episode_pass_rows(14400, 43264, None, 16384) == 2048
    assert "FIRST PASS SMALL: this forward takes 2048 rows (one block) instead of 14400" in caplog.text
    assert EX.episode_pass_rows(14400, 41216, None, 16384) == 2048      # a second forward of waiting stays small ...
    assert EX.episode_pass_rows(14400, 39168, None, 16384) == 14400     # ... the third is today's width again
    run._first_small_n = 0
    for change, back in (
        (lambda: monkeypatch.setenv(HR.PIECES_ENV, "1"), lambda: monkeypatch.setenv(HR.PIECES_ENV, "cards")),         # one piece a pass: nothing to gain
        (lambda: monkeypatch.setenv(EX.FIRST_SMALL_ENV, "0"), lambda: monkeypatch.delenv(EX.FIRST_SMALL_ENV)),         # the switch
        (lambda: setattr(run, "phase", "swap"), lambda: setattr(run, "phase", "lendopen")),                           # the READY is not due yet
        (lambda: setattr(run, "swap", SimpleNamespace()), lambda: setattr(run, "swap", SimpleNamespace(place=1))),    # not layer-bound
        (lambda: monkeypatch.setattr(EX, "_sched_alone", lambda s: False), lambda: monkeypatch.setattr(EX, "_sched_alone", lambda s: True)),
    ):
        change()
        assert EX.episode_pass_rows(14400, 43264, None, 16384) == 14400 and getattr(run, "_first_small_n", 0) == 0
        back()
    assert EX.episode_pass_rows(14400, 4000, None, 16384) == 14400      # two blocks or less left: the decided width
    assert EX.episode_pass_rows(2048, 43264, None, 16384) == 2048       # already a block
    assert EX.episode_pass_rows(14400, 43264, None, 16384) == 2048


def test_121_the_build_leaves_the_stream_blocks_to_the_first_wave_when_todays_pool_still_holds_the_bytes(monkeypatch, caplog):
    import logging

    from flliper.srt import formhp_pf2b_lbswap as LS2
    from flliper.srt import formhp_pfpool as PP

    made = []
    fw = SimpleNamespace(device=SimpleNamespace(type="cuda"), cap=512, lazy2=False, prepare=lambda layer: made.append(layer) or True)
    run = SimpleNamespace(lb_sender=SimpleNamespace(form_wave=fw, _lb_layer0=0), episode=9)
    monkeypatch.setattr(LS2, "host_stream_mib", lambda: 2816.0)
    monkeypatch.setattr(LS2, "ahead_booked", lambda: True)
    monkeypatch.setattr(PP, "kept_bytes", lambda: 4288 << 20)
    monkeypatch.setattr(EX.torch.cuda, "mem_get_info", lambda dev: ((2879 << 20), (32111 << 20)))      # Z1C36: 63 MiB left after the blocks
    with caplog.at_level(logging.INFO):
        EX._lb_stream_block(run)
    assert made == [] and fw.lazy2 is True
    assert "left to the first wave: the card has 2879 MiB free, the block(s) and the pass's first allocations need 3584 MiB" in caplog.text
    fw.lazy2 = False
    monkeypatch.setattr(EX.torch.cuda, "mem_get_info", lambda dev: ((3700 << 20), (32111 << 20)))      # room for both: the build allocates
    EX._lb_stream_block(run)
    assert made == [0] and fw.lazy2 is False
    monkeypatch.setattr(PP, "kept_bytes", lambda: 0)                                                    # no kept pool ...
    monkeypatch.setattr(EX.torch.cuda, "mem_get_info", lambda dev: ((100 << 20), (32111 << 20)))
    # ... (121) allocated "whatever is free" here. (378), Z1E21: that was the OOM ("tried 800 MiB with 145 MiB free") -- the room booked for
    # the blocks had not grown yet. Since (378) a card that does not hold the blocks leaves them to the first wave, kept pool or not; the switch
    # restores (121)'s rule
    monkeypatch.delenv(EX.STREAM_BUILD_FREE_CHECK_ENV, raising=False)
    EX._lb_stream_block(run)
    assert made == [0] and fw.lazy2 is True
    fw.lazy2 = False
    monkeypatch.setenv(EX.STREAM_BUILD_FREE_CHECK_ENV, "0")
    EX._lb_stream_block(run)
    assert made == [0, 0] and fw.lazy2 is False


def test_122_the_attempt_waits_in_the_forward_while_its_granted_region_opens():
    run = EX.EpisodeRun.__new__(EX.EpisodeRun)
    run.phase = "lendopen"
    run.own, run.host_open_due, run.region_fut = None, ("cfg", "lay", "writers", 1), None
    assert run._region_opening() is False                 # not granted yet: the next forward's ask decides (no spin for an event that cannot come)
    run.host_open_due, run.region_fut = None, object()
    assert run._region_opening() is True                  # granted, the side thread opens the region: the LEND goes out in this forward
    run.own = object()
    assert run._region_opening() is False                 # opened
    run.own, run.phase = None, "lend"
    assert run._region_opening() is False


def test_124_the_attempt_becomes_ready_in_the_seam_and_its_first_pass_carries_pieces(monkeypatch, caplog):
    """Z1C39: the one-block first stage pass cost 3.0 s (a whole load of the 5090's layers for 2048 rows) in front of the piece pass."""
    import logging

    from flliper.srt import formhp_pf2b_auxpieces as AP
    from flliper.srt import formhp_pf2b_book as PB

    stages = [SimpleNamespace(card="5090", l0=0, l1=30), SimpleNamespace(card="3080a", l0=30, l1=39), SimpleNamespace(card="3080b", l0=39, l1=48)]
    calls = []

    class _Run(SimpleNamespace):
        def advance(self, mr, fb):
            calls.append((mr, fb))
            if self.reach:
                self.phase = "ready"
                live["w"] = 2048
            return self.phase == "ready"

    def mk(**kw):
        d = dict(phase="lendopen", swap=SimpleNamespace(place=1), plan=SimpleNamespace(width=2048, stages=stages), episode=5, own=None,
                 host_open_due=("cfg",), extra_gen=7, region_fut=None, reach=True, went=False, lb_sender=object(), ep=SimpleNamespace(forced=None),
                 order=SimpleNamespace(plan_segments=lambda: [("5090", 0, 30), ("3080a", 30, 39), ("3080b", 39, 48)]))
        d.update(kw)
        return _Run(**d)

    live = {"w": 0}
    monkeypatch.setattr(EX, "_sched_alone", lambda sched: True)
    monkeypatch.setattr(EX, "_dual_capture_active", lambda: False)
    monkeypatch.setattr(AP, "on", lambda: True)
    monkeypatch.setattr(HR, "live_width", lambda: live["w"])
    monkeypatch.setattr(HR, "measured", lambda: (2048, 1 << 30, 1 << 29))
    monkeypatch.setattr(PB, "extra_granted", lambda gen: True)
    monkeypatch.setitem(EX._EX, "mr", "runner")
    monkeypatch.delenv(EX.FIRST_WIDE_ENV, raising=False)
    monkeypatch.delenv(HR.PIECES_ENV, raising=False)
    run = mk()
    monkeypatch.setitem(EX._EX, "ex", SimpleNamespace(run=run))
    with caplog.at_level(logging.INFO):
        assert EX._ready_in_seam(14400, 57600, None) is True
    assert calls == [("runner", None)] and run._ready_in_seam is True and "READY IN THE SEAM" in caplog.text
    assert EX._pass_pipeline() == (3, False)                         # READY in the seam: the first stage pass may carry the cards' pieces
    assert EX._ready_in_seam(14400, 57600, None) is False            # once an attempt
    # not due / not safe: nothing is advanced here
    for kw, patch in (
        (dict(phase="swap"), None),
        (dict(swap=SimpleNamespace()), None),
        (dict(), ("grant", lambda gen: None)),                       # the grant is a later ask's
        (dict(), ("measured", None)),                                # the boot's first episode
        (dict(), ("alone", None)),
        (dict(), ("switch", None)),
    ):
        calls.clear()
        live["w"] = 0
        r2 = mk(**kw)
        monkeypatch.setitem(EX._EX, "ex", SimpleNamespace(run=r2))
        if patch and patch[0] == "grant":
            monkeypatch.setattr(PB, "extra_granted", patch[1])
        if patch and patch[0] == "measured":
            monkeypatch.setattr(HR, "measured", lambda: None)
        if patch and patch[0] == "alone":
            monkeypatch.setattr(EX, "_sched_alone", lambda sched: False)
        if patch and patch[0] == "switch":
            monkeypatch.setenv(EX.FIRST_WIDE_ENV, "0")
        assert EX._ready_in_seam(14400, 57600, None) is False and calls == [], (kw, patch)
        monkeypatch.setattr(PB, "extra_granted", lambda gen: True)
        monkeypatch.setattr(HR, "measured", lambda: (2048, 1 << 30, 1 << 29))
        monkeypatch.setattr(EX, "_sched_alone", lambda sched: True)
        monkeypatch.delenv(EX.FIRST_WIDE_ENV, raising=False)
    # an attempt that does not reach READY here: said, the one-block first pass of (119) stands
    r3 = mk(reach=False)
    monkeypatch.setitem(EX._EX, "ex", SimpleNamespace(run=r3))
    live["w"] = 0
    with caplog.at_level(logging.INFO):
        assert EX.ready_before_room(57600, None) is False
        assert EX.episode_pass_rows(14400, 57600, None, 16384) == 2048
    assert "READY in the seam not reached" in caplog.text and getattr(r3, "_ready_in_seam", False) is False
    # (124b) Z1C45: the READY came in the seam BEHIND the room decision -- the pieces pass ran in today's room ("room=6144 MiB", no "ASK
    # sized" before it) and the 5090 ran out ("tried 192 MiB with 41 MiB free"). The seam where the rows are fixed never makes an attempt READY;
    # the scheduler hook asks ``ready_before_room`` first (before the width and the room are decided), the width unknown there
    r4 = mk(reach=True)
    monkeypatch.setitem(EX._EX, "ex", SimpleNamespace(run=r4))
    calls.clear()
    assert EX.episode_pass_rows(14400, 57600, None, 16384) == 2048 and calls == [] and not getattr(r4, "_ready_in_seam", False)
    assert EX.ready_before_room(57600, None) is True and calls == [("runner", None)] and r4._ready_in_seam is True
    assert EX.ready_before_room(57600, None) is False                # once an attempt
    import inspect

    from flliper.srt import formhp_scheduler_hooks as SHK

    src = inspect.getsource(SHK.chunk_fit_width)
    assert src.index("ready_before_room(") < src.index("fit.decide(") < src.index("fit.room(") < src.index("episode_pass_rows("), \
        "the READY must be asked before the pass's width and room are decided"
    # (124c) Z1C47: the grant comes WITH the room decision -- the ask in front of it never fired. Asked again right behind the first room
    # decision, and a READY there is followed by a room decision of its own before anything else
    i1 = src.index("fit.room(")
    i2 = src.index("ready_before_room(", i1)
    i3 = src.index("fit.room(", i2)
    assert i1 < i2 < i3 < src.index("_room_converge(") and src[i2:i3].count("\n") <= 3, "a READY behind the room decision must decide the room again at once"


def test_175_todays_kept_pool_goes_before_the_stream_blocks(monkeypatch, caplog):
    """Z1C80: "stream block(s) left to the first wave: the card has 2695 MiB free ... need 3584 MiB ...; today's kept pass pool holds
    4488 MiB" -> the household credited that pool at the READY ("grant room 6912->3840 ... pool 4205"), the blocks fell into the first block
    ("PEAK-BLOCK ... 4748 MiB"), the card ran dry, the server was gone. The kept pool is released at the build, the cache goes back, the
    blocks are allocated there; a pass that stands / nothing kept / the switch off = the way of before."""
    import logging
    import types

    from flliper.srt import formhp_pf2b_exec as EXm
    from flliper.srt import formhp_pfpool as PPm

    MIBb = 1 << 20
    st = {"free": 2695 * MIBb, "kept": 4488 * MIBb, "emptied": 0, "released": 0}

    def release(why=""):
        st["released"] += 1
        n, st["kept"] = st["kept"], 0
        st["pending"] = n
        return n

    def empty_cache():
        st["emptied"] += 1
        st["free"] += st.pop("pending", 0)

    from flliper.srt import formhp_pf2b_lbswap as LBSm

    monkeypatch.setattr(LBSm, "host_stream_mib", lambda: 2816.0)          # two blocks (the room is measured on the device)
    monkeypatch.setattr(PPm, "release", release)
    monkeypatch.setattr(PPm, "kept_bytes", lambda: st["kept"])
    monkeypatch.setattr(EXm.torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(EXm.torch.cuda, "mem_get_info", lambda dev=None: (st["free"], 32110 * MIBb))
    fw = types.SimpleNamespace(device=types.SimpleNamespace(type="cuda", index=0))
    run = types.SimpleNamespace(episode=11)
    why = EXm._stream_build_short(fw)
    assert "the card has 2695 MiB free" in why and "today's kept pass pool holds 4488 MiB" in why
    monkeypatch.delenv(EXm.STREAM_POOL_FIRST_ENV, raising=False)
    assert EXm.stream_pool_first_on()
    with caplog.at_level(logging.INFO):
        assert EXm._stream_pool_first(run, fw, why) == ""
    assert st["released"] == 1 and st["emptied"] == 1 and st["free"] == (2695 + 4488) * MIBb
    assert "today's kept pool (4488 MiB) went BEFORE the stream blocks -- driver-free 2695 -> 7183 MiB" in caplog.text
    assert "are allocated at the stage's build" in caplog.text
    # nothing released (a pass stands): the reason of before is returned, nothing is emptied
    monkeypatch.setattr(PPm, "release", lambda why="": 0)
    assert EXm._stream_pool_first(run, fw, "x") == "x" and st["emptied"] == 1
    monkeypatch.setenv(EXm.STREAM_POOL_FIRST_ENV, "0")
    assert not EXm.stream_pool_first_on()
    import inspect

    src = inspect.getsource(EXm._lb_stream_block)
    assert src.index("why = _stream_pool_first(run, fw, why)") < src.index("fw.lazy2 = bool("), "the pool goes before the lazy decision"


def test_378_a_booked_room_that_has_not_grown_is_no_room_for_the_stream_blocks(monkeypatch, caplog):
    """(378) formhp-pf2b-streamroom-1129. Z1E21 29.11.: "grant room 0->4560 ... grund=booked only ... victims start when room() really
    grows", then at the stage's build "ROOM-LAYOUT at the READY: ... room=0 MiB", "5090 stream block: 512 experts (2992 MiB booked, driver-free fell
    by 1160 MiB)", "VRAMLEDGER OOM ... tried 800 MiB with 145 MiB free", "the second stream block is not allocated". No kept pass pool stood, and
    without one the build never looked at the card. Now: short -> the blocks go to the first wave (lazy2), nothing is allocated at the build."""
    import logging
    import types

    from flliper.srt import formhp_pf2b_exec as EXm
    from flliper.srt import formhp_pf2b_lbswap as LBSm
    from flliper.srt import formhp_pfpool as PPm

    MIBb = 1 << 20
    st = {"free": 1305 * MIBb}
    monkeypatch.setattr(LBSm, "host_stream_mib", lambda: 2992.0)
    monkeypatch.setattr(LBSm, "ahead_booked", lambda: True)
    monkeypatch.setattr(PPm, "kept_bytes", lambda: 0)
    monkeypatch.setattr(PPm, "release", lambda why="": 0)
    monkeypatch.setattr(EXm.torch.cuda, "mem_get_info", lambda dev=None: (st["free"], 32110 * MIBb))
    monkeypatch.delenv(EXm.STREAM_BUILD_FREE_CHECK_ENV, raising=False)
    monkeypatch.delenv(EXm.STREAM_POOL_FIRST_ENV, raising=False)
    fw = types.SimpleNamespace(device=types.SimpleNamespace(type="cuda", index=0), lazy2=False, cap=512)
    prepared = []
    fw.prepare = lambda layer: prepared.append(layer) or True
    # the wall of the metal: with the switch off the function says "allocate" on a card with 1305 MiB free for 2992 MiB of blocks
    monkeypatch.setenv(EXm.STREAM_BUILD_FREE_CHECK_ENV, "0")
    assert EXm._stream_build_short(fw) == ""
    monkeypatch.delenv(EXm.STREAM_BUILD_FREE_CHECK_ENV)
    assert EXm.stream_build_free_check_on()
    why = EXm._stream_build_short(fw)
    assert "the card has 1305 MiB free, the block(s) need 3392 MiB (2992 + the hard line 400)" in why and "has not grown yet" in why, why
    run = types.SimpleNamespace(episode=4, lb_sender=types.SimpleNamespace(form_wave=fw, _lb_layer0=0))
    with caplog.at_level(logging.INFO):
        EXm._lb_stream_block(run)
    assert prepared == [] and fw.lazy2 is True, "the blocks were allocated at the build although the card does not hold them"
    assert "5090 stream block(s) left to the first wave: the card has 1305 MiB free" in caplog.text
    # the room has grown (the ordinary episode: Z1E20 ~6.5 GiB free at the build): allocated at the build, as before
    st["free"] = 6533 * MIBb
    fw.lazy2 = False
    assert EXm._stream_build_short(fw) == ""
    EXm._lb_stream_block(run)
    assert prepared == [0] and fw.lazy2 is False
    # just above the blocks + the hard line: allocated; one MiB below: left to the wave
    st["free"] = (2992 + 400) * MIBb
    assert EXm._stream_build_short(fw) == ""
    st["free"] = (2992 + 399) * MIBb
    assert EXm._stream_build_short(fw) != ""
    # a CPU build never asks the card
    assert EXm._stream_build_short(types.SimpleNamespace(device=types.SimpleNamespace(type="cpu"))) == ""


def test_329_the_episodes_freed_stream_block_goes_on_to_the_driver_at_its_end(monkeypatch, caplog):
    """formhp-pf2b-endcache-1129 (329). Z1D89 29.11.: "general 4518 (whole 4107, largest block 2700)" stood in torch's cache when the
    request's tail of 65 rows took 667 MiB from the driver ("free_at_peak=529"; with 16-block pieces "NEAR-OOM ... 67 MiB", "165 MiB") -- a
    cached block serves only the stream that cut it."""
    import logging

    from flliper.srt import formhp_pfpool as PP

    free = [1196 << 20]
    calls = []

    def _empty():
        calls.append("empty")
        free[0] += 4107 << 20

    monkeypatch.setattr(EX.torch.cuda, "empty_cache", _empty)
    monkeypatch.setattr(EX.torch.cuda, "mem_get_info", lambda dev=None: (free[0], 32607 << 20))
    monkeypatch.setattr(PP, "active", lambda: False)
    monkeypatch.delenv(EX.END_CACHE_BACK_ENV, raising=False)
    dev = SimpleNamespace(type="cuda", index=0)
    run = SimpleNamespace(episode=7)
    n0 = int(EX.END_CACHE_STATS["calls"])
    with caplog.at_level(logging.INFO):
        got = EX._host_cache_back(run, dev, 2700 << 20)
    assert got == 4107 << 20 and calls == ["empty"] and int(EX.END_CACHE_STATS["calls"]) == n0 + 1
    assert "4107 MiB of wholly free segments went back to the DRIVER (driver-free 1196 -> 5303 MiB" in caplog.text
    # nothing was released / a CPU build / the switch off / a pool pass stands: the cache is left alone
    assert EX._host_cache_back(run, dev, 0) == 0
    assert EX._host_cache_back(run, SimpleNamespace(type="cpu"), 2700 << 20) == 0
    monkeypatch.setenv(EX.END_CACHE_BACK_ENV, "0")
    assert EX._host_cache_back(run, dev, 2700 << 20) == 0
    monkeypatch.delenv(EX.END_CACHE_BACK_ENV, raising=False)
    monkeypatch.setattr(PP, "active", lambda: True)
    s0 = int(EX.END_CACHE_STATS["skipped_pass"])
    assert EX._host_cache_back(run, dev, 2700 << 20) == 0 and int(EX.END_CACHE_STATS["skipped_pass"]) == s0 + 1
    assert calls == ["empty"]                                              # one empty in all of it


def test_329_the_room_end_hands_the_freed_block_on_only_where_one_was_freed(monkeypatch):
    seen = []
    monkeypatch.setattr(EX, "_host_cache_back", lambda run, dev, nb: seen.append((getattr(dev, "type", "?"), int(nb))) or 0)
    monkeypatch.setattr(EX, "_host_pool_back", lambda run: None)
    monkeypatch.setattr(EX.torch.cuda, "memory_allocated", lambda dev=None: 0)

    class _FW:
        def __init__(self, dev, n):
            self.device, self.blk, self._n = dev, object(), n

        def close(self):
            self.blk = None
            return self._n

    on_card = SimpleNamespace(episode=3, lb_sender=SimpleNamespace(form_wave=_FW(SimpleNamespace(type="cuda", index=0), 2700 << 20)))
    EX._host_room_end(on_card)
    assert seen == [("cuda", 2700 << 20)]
    EX._host_room_end(SimpleNamespace(episode=4, lb_sender=SimpleNamespace(form_wave=_FW(SimpleNamespace(type="cpu"), 64 << 20))))   # a desk run
    EX._host_room_end(SimpleNamespace(episode=5, lb_sender=None))                                                              # not layer-bound
    assert seen == [("cuda", 2700 << 20)]
