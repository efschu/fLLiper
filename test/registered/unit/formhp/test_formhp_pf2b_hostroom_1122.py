"""formhp-pf2b-hostroom-1122 -- plan step 2: the 5090's working memory in a layer-bound PF2b episode by MEASURED need.

Z1B76 (dcc9de0117, FLLIPER_FORMHP_PF2B_DENSE_FREE=0), 27 blocks: a 5090 block (30 layers, <= 2048 rows) took a 562-628 MiB pass pool + <= 310 MiB
outside it; the chunk room asked the household 9.9-11.7 GiB at every pass start (today's price of a 5120-7296-row chunk on the whole model + 6450 MiB "PF2b
extra" of the multi-sender form that never arrives layer-bound) and 8.4-9.9 GiB of expert rows stood booked as room.

(1) the measure: only a pool pass that ENDS inside a stage pass of a READY layer-bound episode is a block; pool bytes + the outside bytes of the same pass;
(2) the need: nothing before the first block, the measured peak (+ margin) up to the widest measured block, proportional beyond it, a pass wider than the
    episode's width is priced at the width;
(3) a multi-sender episode, the switch off and the episode's end are today's sizing;
(4) ChunkFit._haus_need_raw asks the block's need (+ K/V staging of the block + the host extra) while the episode is READY, today's price otherwise;
(5) the host need of the layer-bound cut: the planner's swapped MiB do not apply, the inboxes of the cut as it is stay.
"""
from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_vramhaus_1108 as vt  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_hostroom as HR  # noqa: E402
from flliper.srt import formhp_pf2b_stages as ST  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(HR.ENV, raising=False)
    monkeypatch.setenv(HR.HOST_WIDE_ENV, "1")     # (104) these tests price the block-by-block form; the wide call: test_formhp_pf2b_hostwide_1124
    HR.reset_for_tests()
    yield
    HR.reset_for_tests()


def _blocks(points, outside=()):
    with HR.block_scope():
        for i, (rows, mib) in enumerate(points, start=1):
            assert HR.note_block(rows, 0 if i == 1 else points[i - 2][1] * MIB, mib * MIB, -1, pass_id=i)   # the first block cut the pool fresh
    for pid, mib in outside:
        HR.note_outside(pid, mib * MIB)


def test_1_only_a_block_of_a_ready_layerbound_episode_is_measured():
    assert not HR.note_block(1920, 0, 562 * MIB, -1, 1)             # no episode, no stage pass
    HR.episode_ready(3, 2048, layerbound=True)
    assert not HR.in_block()
    assert not HR.note_block(1920, 0, 562 * MIB, -1, 1)             # a pool pass of today's path beside the episode: not a block
    with HR.block_scope():
        assert HR.in_block()
        assert HR.note_block(1664, 0, 628 * MIB, 300 * MIB, 4)      # the pool was cut fresh by this block
        assert HR.note_block(1920, 628 * MIB, 562 * MIB, 310 * MIB, 5)
        assert not HR.note_block(0, 0, 562 * MIB, -1, 6) and not HR.note_block(64, 0, 0, -1, 7)
    assert HR.measured() == (1920, 628 * MIB, 0)                    # the widest rows, the largest fresh pool (>= allocated peak x ALLOC_OVER = 415)
    assert not HR.note_outside(9, 400 * MIB)                        # another pass's outside bytes: not this block's
    assert HR.note_outside(4, 308 * MIB) and HR.note_outside(5, 102 * MIB)
    assert HR.measured() == (1920, 628 * MIB, 308 * MIB)
    assert not HR.note_outside(4, 999 * MIB)                        # read once


def test_1b_a_pool_kept_from_todays_passes_is_not_the_blocks_need():
    """Z1B78: "pool_start_mib=2344 pool_after_mib=2344 ... dropped=0 ... alloc_peak_mib=388" on every block -- the pool was the one today's
    6-7k-row passes had cut before the READY; the first version read 2832 MiB as the block's need. A pool that was not cut fresh in THIS episode does not
    count; the block's allocated peak (x the allocator's reserve) does."""
    HR.episode_ready(1, 2048, layerbound=True)
    with HR.block_scope():
        assert HR.note_block(2048, 2344 * MIB, 2344 * MIB, 388 * MIB, 1)
        assert HR.note_block(256, 2344 * MIB, 2346 * MIB, 383 * MIB, 2)
    rows, pool, outside = HR.measured()
    assert rows == 2048 and outside == 0
    assert pool == int(388 * MIB * HR.ALLOC_OVER) and pool < 600 * MIB
    assert not HR._EP["fresh"]
    HR.episode_end(1)
    HR.episode_ready(2, 2048, layerbound=True)                      # the next episode's READY dropped the kept pool: its first block cuts a fresh one
    with HR.block_scope():
        assert HR.note_block(1984, 0, 704 * MIB, 606 * MIB, 3)
        assert HR.note_block(2048, 704 * MIB, 704 * MIB, 436 * MIB, 4)
    assert HR._EP["fresh"]
    assert HR.measured() == (2048, int(606 * MIB * HR.ALLOC_OVER), 0)   # 812 MiB: the allocated peak x reserve tops the fresh pool's 704


def test_1c_a_pass_takes_whole_blocks(monkeypatch):
    """Z1B78: 6336-row passes = 3 x 2048 + a 192-row block that streamed the 5090's absent experts a fourth time (8.4-10.3 s for 192 rows, 7 of 28 blocks)."""
    assert HR.whole_block_rows(6336, 40000) == 6336                 # no READY layer-bound episode: the decided width
    HR.episode_ready(1, 2048, layerbound=True)
    assert HR.whole_block_rows(6336, 40000) == 6144                 # whole blocks; the 192 rows ride in the next pass
    assert HR.whole_block_rows(7296, 40000) == 6144
    assert HR.whole_block_rows(6144, 40000) == 6144                 # already whole
    assert HR.whole_block_rows(1920, 40000) == 1920                 # below one block: as decided (one block either way)
    assert HR.whole_block_rows(6336, 6336) == 6336                  # the request's last pass: its tail has to be computed anyway
    assert HR.whole_block_rows(6336, 5000) == 6336
    assert HR.whole_block_rows(6336, None) == 6336                  # the rest unknown: as decided
    assert HR._EP["cut"] == 2
    assert EX.whole_block_rows(6336, 40000) == 6144                 # the scheduler hook's seam
    monkeypatch.setenv(HR.WHOLE_ENV, "0")
    assert HR.whole_block_rows(6336, 40000) == 6336
    monkeypatch.delenv(HR.WHOLE_ENV)
    HR.episode_end(1)
    assert EX.whole_block_rows(6336, 40000) == 6336


def test_1d_the_ready_drops_the_pool_kept_from_todays_passes(monkeypatch, caplog):
    from flliper.srt import formhp_pfpool as PP

    asked = []
    monkeypatch.setattr(PP, "request_drop", lambda want: asked.append(bool(want)))
    monkeypatch.setattr(PP, "kept_bytes", lambda: 2344 * MIB)
    run = types.SimpleNamespace(episode=7)
    EX._host_pool_fresh(run)
    assert asked == []                                              # no READY layer-bound episode: nothing is asked of the pool
    HR.episode_ready(7, 2048, layerbound=True)
    with caplog.at_level(logging.INFO):
        EX._host_pool_fresh(run)
    assert asked == [True]
    assert any("the pool kept from today's passes (2344 MiB) is dropped before the first block" in r.getMessage() for r in caplog.records)
    monkeypatch.setattr(PP, "kept_bytes", lambda: 0)
    EX._host_pool_fresh(run)
    assert asked == [True]                                          # nothing kept: nothing to drop (a standing request would hit a LATER pass)


def test_2_the_need_is_the_measured_peak_proportional_only_beyond_the_widest_block():
    HR.episode_ready(1, 2048, layerbound=True)
    assert HR.need_bytes(2048) is None                              # nothing measured in this boot: today's ask
    _blocks([(1664, 628), (1920, 562)], outside=[(1, 308)])
    peak = (628 + 308) * MIB
    want = int(peak * (1.0 + HR.MARGIN_FRAC) + HR.MARGIN_MIB * MIB)
    assert HR.need_bytes(448) == (want, 448)                        # no slope assumed below the measured peak
    assert HR.need_bytes(1920) == (want, 1920)
    wide = HR.need_bytes(7296)                                      # the chunk room's wish width: the 5090 computes it as blocks of the episode's width
    assert wide[1] == 2048
    assert wide[0] == int(peak * (2048 / 1920) * (1.0 + HR.MARGIN_FRAC) + HR.MARGIN_MIB * MIB)
    HR.episode_end(1)
    HR.episode_ready(2, 16384, layerbound=True)                     # step 3's width, before a block of that width ran: proportional to the rows
    assert HR.need_bytes(16384)[0] == int(peak * (16384 / 1920) * (1.0 + HR.MARGIN_FRAC) + HR.MARGIN_MIB * MIB)


def test_3_multi_sender_switch_off_and_the_end_are_todays_sizing(monkeypatch, caplog):
    HR.episode_ready(1, 2048, layerbound=True)
    _blocks([(1920, 562)])
    assert HR.need_bytes(1920) is not None
    with caplog.at_level(logging.INFO):
        HR.note_ask(1100 * MIB, 10304 * MIB, 6450 * MIB)
        HR.episode_end(1)
    assert HR.need_bytes(1920) is None and HR.live_width() == 0
    lines = [r.getMessage() for r in caplog.records]
    assert any(" ASK sized 1100 MiB" in m and "today's ask 10304 MiB" in m for m in lines)
    assert any(" END asks=1 sized_mib=1100 todays_mib=10304 (of it host extra 6450) blocks=1 fresh_pool=1 whole_block_cuts=0 " in m for m in lines)
    HR.episode_ready(2, 2048, layerbound=False)                     # the multi-sender form: its experts DO move to the 5090
    assert HR.need_bytes(1920) is None
    monkeypatch.setenv(HR.ENV, "0")
    HR.episode_ready(3, 2048, layerbound=True)
    assert HR.need_bytes(1920) is None                              # the measure of the boot stands, the switch is off
    assert HR.measured() is not None


def test_4_the_chunk_room_asks_the_blocks_need_while_the_episode_is_ready(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    vh.reset_for_tests()
    f, _ex = vt._room_fit(monkeypatch, transient_mib=5000)
    f.sample = (1000, 1)
    monkeypatch.setattr(cf, "_pf2b_host_extra", lambda: 176 * MIB)
    running = [True]
    monkeypatch.setattr(cf, "_pf2b_extra_running", lambda: running[0])
    monkeypatch.setattr(cf, "_kv_staging", lambda rows: int(rows) * 1024)
    today = f._haus_need_raw(7296)
    assert today == max(0, int(cf._effective_raw(7296, f.sample, cf.plan_need_bytes, f.demand_mib_per_row, cf.ring_bytes, f.demand_fit()))) + 7296 * 1024 + 176 * MIB
    HR.episode_ready(1, 2048, layerbound=True)
    assert f._haus_need_raw(7296) == today                          # READY but unmeasured: today's ask
    _blocks([(1920, 562)], outside=[(1, 310)])
    block, rows = HR.need_bytes(7296)
    assert rows == 2048
    assert f._haus_need_raw(7296) == block + 2048 * 1024 + 176 * MIB  # the block, its K/V staging, the host extra as it stands
    assert f._haus_need_bytes(7296) == f._haus_need_raw(7296)
    assert HR._EP["asks"] >= 1 and HR._EP["today"] == today and HR._EP["extra"] == 176 * MIB
    # the second condition: without a standing PF2b booking the sizing is ended (named) and the ask is today's -- a sizing never outlives its episode
    running[0] = False
    with caplog.at_level(logging.INFO):
        assert f._haus_need_raw(7296) == today
    assert HR.live_width() == 0
    assert any("END forced: no PF2b booking stands" in r.getMessage() for r in caplog.records)
    running[0] = True
    assert f._haus_need_raw(7296) == today                          # ended is ended
    HR.episode_ready(2, 2048, layerbound=True)
    assert f._haus_need_raw(7296) == block + 2048 * 1024 + 176 * MIB  # the boot's measure serves the next episode from its READY on
    HR.episode_end(2)
    assert f._haus_need_raw(7296) == today
    vh.reset_for_tests()


def test_6_every_end_path_ends_the_sizing(caplog):
    """The executor's one end line calls ``_host_room_end``: the own episode's sizing ends, and a sizing of ANOTHER episode found standing is ended too."""
    HR.episode_ready(4, 2048, layerbound=True)
    EX._host_room_end(types.SimpleNamespace(episode=4))
    assert HR.live_width() == 0
    HR.episode_ready(5, 2048, layerbound=True)
    with caplog.at_level(logging.INFO):
        EX._host_room_end(types.SimpleNamespace(episode=6))
    assert HR.live_width() == 0
    assert any("END forced: episode 6 ended while another episode's sizing stood" in r.getMessage() for r in caplog.records)


def _plan(stages, width=2048, host=6274.0):
    return types.SimpleNamespace(stages=stages, width=width, need_mib={"5090": host, "3080a": 3162.0, "3080b": 3168.0})


def test_5_the_layerbound_host_need_drops_the_swapped_mib(monkeypatch):
    fam = ST.families(48)
    lb = [ST.Stage("5090", 0, 30, sum(1 for x in range(0, 30) if fam[x])), ST.Stage("3080a", 30, 39, sum(1 for x in range(30, 39) if fam[x])),
          ST.Stage("3080b", 39, 48, sum(1 for x in range(39, 48) if fam[x]))]
    base, note = EX.lb_host_need(_plan(lb), 6274.0)
    assert base == 0.0                                              # the 5090 first: no hand-off inbox of its own, no expert lands on it
    assert "planner's host need 6274 MiB" in note and "no expert moves to the 5090" in note
    last = [ST.Stage("3080a", 0, 9, 0), ST.Stage("5090", 9, 48, 0)]  # a cut with the 5090 behind a partner keeps its inbox
    base2, _note2 = EX.lb_host_need(_plan(last), 6274.0)
    assert base2 == pytest.approx(ST.inbox_mib(2048)) and 0.0 < base2 < 6274.0
    assert EX.lb_host_need(_plan(lb), 0.0) == (0.0, "")              # nothing to drop
    monkeypatch.setenv(HR.ENV, "0")
    assert EX.lb_host_need(_plan(lb), 6274.0) == (6274.0, "")        # the switch off: the planner's figure


def test_7_the_reshape_want_is_the_blocks_need_a_few_times_per_episode(monkeypatch, caplog):
    step = 256 * MIB
    monkeypatch.setenv(HR.RESHAPE_ENV, "1")                          # (52e): default OFF -- the unsafe form, on only by the switch
    assert HR.reshape_want(8732 * MIB, 0, step) is None             # no READY layer-bound episode
    HR.episode_ready(1, 2048, layerbound=True)
    assert HR.reshape_want(8732 * MIB, 0, step) is None             # nothing measured: the first blocks of a boot run in today's room
    assert HR._EP["reshape"] == 0
    _blocks([(1984, 714)], outside=[(1, 162)])
    need = HR.need_bytes(2048)[0]
    with caplog.at_level(logging.INFO):
        assert HR.reshape_want(8732 * MIB, 0, step) == need
    assert any("RESHAPE try 1/3: the standing room 8732 MiB goes to the block's" in r.getMessage() for r in caplog.records)
    assert HR.reshape_want(need + step, 0, step) is None            # the room is there (within one step): no try spent
    assert HR._EP["reshape"] == 1
    assert HR.reshape_want(8430 * MIB, 60 * MIB, step) == need + 60 * MIB
    assert HR.reshape_want(8086 * MIB, 0, step) == need
    assert HR.reshape_want(8086 * MIB, 0, step) is None             # RESHAPE_TRIES spent: the household's own decisions from here
    assert HR._EP["reshape"] == HR.RESHAPE_TRIES and HR._EP["reshape_from"] == 8732 * MIB
    HR.note_pool_release(714 * MIB)
    with caplog.at_level(logging.INFO):
        HR.episode_end(1)
    assert any("reshape_tries=3 (room 8732 -> want" in r.getMessage() and "pool released 714 MiB" in r.getMessage() for r in caplog.records)
    HR.episode_ready(2, 2048, layerbound=True)                      # the next episode: the boot's measure stands, the tries start over
    assert HR.reshape_want(8732 * MIB, 0, step) == need
    monkeypatch.setenv(HR.RESHAPE_ENV, "0")
    assert HR.reshape_want(8732 * MIB, 0, step) is None
    monkeypatch.delenv(HR.RESHAPE_ENV)
    assert HR.reshape_want(8732 * MIB, 0, step) is None             # (52e) the DEFAULT is off: Z1B82 died of the reshape (Xid 13 MMU fault on the 5090)
    assert not HR.reshape_on()


def test_8_the_room_goes_to_the_blocks_need_at_the_first_decision_of_a_measured_episode(monkeypatch):
    """Z1B79: the household decided "grant room 8732->0" and the room stood at 8086-8732 MiB to the episode's end -- "(partial: card free 3657 MiB pays
    302 of 8732 MiB ...; return capped: pending pass needs 2423 MiB" and the kept pass pool in the held cells. ChunkFit.room takes the episode's own cause: the
    kept pool is released, the room goes to the block's measured need, nothing is kept back for the pending pass (the harness has no card: the give-back is not
    driver-bound, so the room lands exactly on the want)."""
    from flliper.srt import formhp_pfpool as PP

    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.setenv(HR.RESHAPE_ENV, "1")                          # (52e): the switch's own path; the default (off) is test_8b
    vh.reset_for_tests()
    f, ex = vt._room_fit(monkeypatch, transient_mib=8732, avail_mib=3400)
    f.sample = (1000, 1)
    released = []
    monkeypatch.setattr(PP, "release", lambda why="give-back": released.append(why) or 714 * MIB)
    monkeypatch.setattr(cf, "_pf2b_extra_running", lambda: True)
    HR.episode_ready(1, 2048, layerbound=True)
    f.room(5952, 40000, decode_live=False, first_rem=40000)         # READY, unmeasured: the household's decision as today, no reshape
    assert released == [] and HR._EP["reshape"] == 0
    before = int(ex.transient)
    _blocks([(1984, 714)], outside=[(1, 162)])
    need = HR.need_bytes(2048)[0]
    f.room(5952, 38000, decode_live=False, first_rem=38000)
    assert released == ["pf2b-episode"]                             # the kept pass pool went first
    assert HR._EP["reshape"] == 1 and HR._EP["reshape_from"] == before
    assert ex.sets and ex.sets[-1] == need and int(ex.transient) == need   # the room is the block's measured need
    assert HR._EP["pool_released"] == 714 * MIB
    n_sets = len(ex.sets)
    f.room(5952, 36000, decode_live=False, first_rem=36000)         # the room is there: the household decides again, no further reshape, no pool release
    assert released == ["pf2b-episode"] and HR._EP["reshape"] == 1
    HR.episode_end(1)
    f.room(5952, 34000, decode_live=False, first_rem=34000)         # outside an episode: nothing of this
    assert released == ["pf2b-episode"]
    assert len(ex.sets) >= n_sets
    vh.reset_for_tests()


def test_9_the_stream_block_is_allocated_outside_the_pass_pool_and_before_the_first_block(monkeypatch):
    """Z1B81: the reshape paid "9246 of 9303 MiB" and 7 of 74 levels came back -- "alias busy: live pool blocks"; "kept[0.18]=708/168" then
    "560/0": the 168 MiB live in the first block's pass pool were FormWave's stream block (64 x 2.64 MiB), allocated at the first wave inside that pool and
    kept for the episode. It is allocated with the pass's route suspended, and already at the stage's build."""
    import contextlib

    import torch

    from flliper.srt import formhp_pf2b_lbswap as LS
    from flliper.srt.layers.moe import formhp_swap_cascade as SC
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as NL

    events = []

    @contextlib.contextmanager
    def outside():
        events.append("enter")
        yield True
        events.append("exit")

    class Block:
        def __init__(self, **kw):
            events.append("alloc")
            self.kw = kw

    monkeypatch.setattr(LS, "_outside_pass_pool", outside)
    monkeypatch.setattr(NL, "MarlinExpertBlock", Block)
    monkeypatch.setattr(SC, "record_land_plan", lambda blk, codec: (["plan"],))
    codec = types.SimpleNamespace(fields=("w",), shapes={"w": ((4, 4), torch.uint8)})
    asked = []
    fw = LS.FormWave(object(), lambda l: asked.append(int(l)) or codec, torch.device("cpu"), wave=64)
    assert fw.prepare(7) is True
    assert asked == [7] and events == ["enter", "alloc", "exit"]     # the allocation sits INSIDE the suspended route
    assert fw.cap == 512 and tuple(fw.blk.kw["w"].shape) == (512, 4, 4) and fw.plan == ["plan"]   # (54): a layer's experts
    assert fw.prepare(7) is False and events == ["enter", "alloc", "exit"]   # once per episode
    assert fw._block(codec) is fw.blk and events == ["enter", "alloc", "exit"]   # the first wave finds it


def test_8b_by_default_the_room_is_not_reshaped_and_no_pool_is_released(monkeypatch):
    """(52e) Z1B82: Xid 13 MMU fault on the 5090 one second after the reshape's map-up committed under a running stage pipeline. Default: the
    household's own decisions, the kept pass pool stays (its blocks keep the alias latch closed)."""
    from flliper.srt import formhp_pfpool as PP

    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    vh.reset_for_tests()
    f, _ex = vt._room_fit(monkeypatch, transient_mib=8732, avail_mib=3400)
    f.sample = (1000, 1)
    released = []
    monkeypatch.setattr(PP, "release", lambda why="give-back": released.append(why) or 0)
    monkeypatch.setattr(cf, "_pf2b_extra_running", lambda: True)
    HR.episode_ready(1, 2048, layerbound=True)
    _blocks([(1984, 714)], outside=[(1, 162)])
    f.room(5952, 38000, decode_live=False, first_rem=38000)
    assert released == [] and HR._EP["reshape"] == 0
    vh.reset_for_tests()


def test_10_the_room_layout_line_reads_held_and_plain_levels_from_the_bottom(monkeypatch):
    """(57) an instrument for the open part of step 2: Z1B79 "ROOM-ALIAS lend held_mib=5826.0" above 2906 MiB of plain unmaps -- inferred from two lines and
    the code; this line READS it: per level what Plan(level) maps beyond the rows of now and what of it the hold covers."""
    lvl = 100 * MIB

    class Arena:
        k_top = 30

        def mapped(self, k):
            return int(k) * lvl

        def alias_held_bytes(self):
            return 10 * lvl

        def alias_returning_bytes(self, k):                          # the hold covers the levels 15..24 (above 4 plain levels 11..14)
            return max(0, min(int(k), 24) - 14) * lvl

    ex = types.SimpleNamespace(k=10, transient=20 * lvl, arena=Arena())
    line = HR.room_layout_line(ex, step=1)
    assert line.startswith("k=10 top=30 room=2000 MiB alias_held=1000 MiB | from the bottom: ")
    assert "levels 11-14 plain (plain 400 MiB, held 0 MiB), levels 15-24 held (plain 0 MiB, held 1000 MiB), levels 25-30 plain (plain 600 MiB, held 0 MiB)" in line
    ex2 = types.SimpleNamespace(k=30, transient=0, arena=Arena())
    assert "nothing lent" in HR.room_layout_line(ex2)
    assert HR.room_layout_line(types.SimpleNamespace(k=1)).startswith("unreadable (")          # never raises
    monkeypatch.setenv(HR.LAYOUT_ENV, "0")
    assert HR.room_layout_line(ex) == "off"


def test_150_a_pf2b_block_with_the_driver_low_returns_the_general_cache_first(monkeypatch, caplog):
    """Z1C60: "tried 192 MiB with 167 MiB free" in an episode's pass pool while "general 1449 (whole 1060 ...)" stood cached -- a
    5090 block of a READY layer-bound episode that starts below the line empties the general cache BEFORE its pool route (the existing
    ``_empty_before``); above the line, outside a block, with the switch at 0: one read, nothing else; an empty that returns nothing is not
    repeated for the next blocks."""
    import logging
    from types import SimpleNamespace

    from flliper.srt import formhp_pf2b_hostroom as HR
    from flliper.srt import formhp_pfpool as PP

    MIB = 1 << 20
    st = {"free": 167 * MIB, "reserved": 50000 * MIB, "returns": 1060 * MIB, "empties": 0, "reads": 0}

    def _info():
        st["reads"] += 1
        return (st["free"], 32607 * MIB)

    def _empty():
        st["empties"] += 1
        st["reserved"] -= st["returns"]
        st["free"] += st["returns"]
        st["returns"] = 0

    tm = SimpleNamespace(cuda=SimpleNamespace(mem_get_info=_info, memory_reserved=lambda: st["reserved"], empty_cache=_empty))
    monkeypatch.setattr(PP, "_BLOCK_LOW", {"skip": 0, "n": 0, "returned": 0, "idle": 0, "said": 0, "free0": -1, "res0": 0, "since": 0, "t": 0.0, "asked": 0})
    monkeypatch.setattr(PP, "_EMPTY", {"want": False, "why": ""})
    # (150c) the default line is the card's hard line (near-OOM 400 MiB), not 768 -- Z1C73: the 768 line fired once an episode (2 s each)
    monkeypatch.delenv(PP.BLOCK_LOW_ENV, raising=False)
    assert PP.BLOCK_LOW_DEFAULT_MIB == 400 and PP.block_low_bytes() == 400 * MIB
    monkeypatch.setenv(PP.BLOCK_LOW_ENV, "768")              # the arithmetic below is the 768 line's
    inb = {"v": False}
    monkeypatch.setattr(HR, "in_block", lambda: inb["v"])
    PP._pf2b_block_low(tm)                                   # no PF2b block: not even a read
    assert st["reads"] == 0 and st["empties"] == 0
    inb["v"] = True
    with caplog.at_level(logging.INFO):
        PP._pf2b_block_low(tm)
    assert st["empties"] == 1 and st["free"] == 1227 * MIB and not PP._EMPTY["want"]
    assert "BLOCK-LOW a PF2b block starts with 167 MiB driver-free (< 768)" in caplog.text and "1060 MiB returned" in caplog.text
    assert PP.block_low_stats()["returned"] == 1060 * MIB
    PP._pf2b_block_low(tm)                                   # above the line now: one read (the cache went back: the driver is asked afresh)
    assert st["empties"] == 1 and st["reads"] == 2
    # (150b) the blocks that follow do NOT ask the driver: the free bytes are the last reading less what torch reserved since
    for _ in range(10):
        PP._pf2b_block_low(tm)
    assert st["reads"] == 2 and st["empties"] == 1, "Z1C72: one mem_get_info a block made the 5090's layer calls 10-50 ms longer"
    st["reserved"] += 600 * MIB                              # torch reserved 600 MiB more since the reading of 1227 MiB free: 627 < 768
    st["free"] = 627 * MIB
    st["returns"] = 500 * MIB
    PP._pf2b_block_low(tm)
    assert st["reads"] == 3 and st["empties"] == 2, "the estimate fell below the line: the driver is asked, the cache goes back"
    PP._pf2b_block_low(tm)                                   # afresh after the empty
    assert st["reads"] == 4
    for _ in range(PP.BLOCK_LOW_EVERY + 1):                  # ... and every BLOCK_LOW_EVERY-th block asks again
        PP._pf2b_block_low(tm)
    assert st["reads"] == 5
    st["free"] = 100 * MIB                                   # low, nothing to return: one empty, then 8 blocks without a try
    st["returns"] = 0
    PP._BLOCK_LOW["free0"] = -1
    PP._pf2b_block_low(tm)
    assert st["empties"] == 3 and PP.block_low_stats()["idle"] == 1
    r0 = st["reads"]
    for _ in range(PP.BLOCK_LOW_SKIP):
        PP._pf2b_block_low(tm)
    assert st["empties"] == 3 and st["reads"] == r0
    PP._pf2b_block_low(tm)
    assert st["empties"] == 4
    monkeypatch.setenv(PP.BLOCK_LOW_ENV, "0")                # the switch off
    monkeypatch.setattr(PP, "_BLOCK_LOW", {"skip": 0, "n": 0, "returned": 0, "idle": 0, "said": 0, "free0": -1, "res0": 0, "since": 0, "t": 0.0, "asked": 0})
    PP._pf2b_block_low(tm)
    assert st["empties"] == 4
    # a request CHUNK-FIT already made for this pass is left alone (its own empty follows)
    monkeypatch.setenv(PP.BLOCK_LOW_ENV, "768")
    PP._EMPTY["want"] = True
    r0 = st["reads"]
    PP._pf2b_block_low(tm)
    assert st["reads"] == r0 and PP._EMPTY["want"]


def test_171_the_episodes_block_need_carries_the_distance_to_the_plan_line(monkeypatch):
    """(171) the ask can carry plan line - hard line so that the episode plans the 5090 for 1 GiB free. (171b) Z1C77, the first boot with it
    ON by default: "CUDA free at the peak 7 MiB", "VRAMLEDGER OOM ... tried 192 MiB with 31 MiB free", the server gone -- not understood, so
    the default is OFF; a run asks for it by the switch ("plan" or MiB)."""
    from flliper.srt import formhp_chunk_fit as CFm
    from flliper.srt import formhp_pf2b_hostroom as HRm

    monkeypatch.setattr(CFm, "plan_line_mib", lambda: 1024)
    monkeypatch.delenv(HRm.PLAN_ROOM_ENV, raising=False)
    assert HRm.plan_room_bytes() == 0, "(171b) default off"
    monkeypatch.setenv(HRm.PLAN_ROOM_ENV, "0")
    assert HRm.plan_room_bytes() == 0
    monkeypatch.setenv(HRm.PLAN_ROOM_ENV, "plan")
    assert CFm.NEAR_OOM_MIB == 400 and HRm.plan_room_bytes() == (1024 - 400) << 20
    monkeypatch.setattr(CFm, "plan_line_mib", lambda: 400)          # a boot that plans to the hard line: no distance to carry
    assert HRm.plan_room_bytes() == 0
    monkeypatch.setenv(HRm.PLAN_ROOM_ENV, "256")
    assert HRm.plan_room_bytes() == 256 << 20
    monkeypatch.setenv(HRm.PLAN_ROOM_ENV, "x")
    assert HRm.plan_room_bytes() == 0
    # it is part of the block's need: the same measure asks that much more
    monkeypatch.setattr(HRm, "live_width", lambda: 2048)
    monkeypatch.setattr(HRm, "measured", lambda: (2048, 500 << 20, 100 << 20))
    monkeypatch.setattr(HRm, "host_wide_now", lambda: 1)
    monkeypatch.delenv(HRm.PLAN_ROOM_ENV, raising=False)
    n0, r0 = HRm.need_bytes(2048)
    monkeypatch.setenv(HRm.PLAN_ROOM_ENV, "624")
    n1, r1 = HRm.need_bytes(2048)
    assert r0 == r1 == 2048 and n1 - n0 == 624 << 20


def test_173_the_block_that_raises_the_measure_is_named(monkeypatch, caplog):
    """Reihe 53: the measure's allocated peak jumped from 3261 to 4748 MiB (the room's ask from 8724 to 11 885) and no line said at which
    block. A block whose peak lies PEAK_SAY_MIB above the measure so far is named once; a block within it is not."""
    import logging

    from flliper.srt import formhp_pf2b_hostroom as HRm

    MIBb = 1 << 20
    monkeypatch.setattr(HRm, "in_block", lambda: True)
    monkeypatch.setitem(HRm._M, "alloc", 3261 * MIBb)
    monkeypatch.setitem(HRm._M, "blocks", 0)
    monkeypatch.setitem(HRm._EP, "blocks", 0)
    monkeypatch.setitem(HRm._LIVE, "episode", 12)
    with caplog.at_level(logging.INFO):
        assert HRm.note_block(16384, 0, 4272 * MIBb, alloc_peak=4748 * MIBb, pass_id=77)
    assert "PEAK-BLOCK: allocated peak 4748 MiB (the measure stood at 3261) at a block of 16384 rows, pass id 77" in caplog.text
    assert HRm._M["alloc"] == 4748 * MIBb
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert HRm.note_block(16384, 4272 * MIBb, 4272 * MIBb, alloc_peak=4800 * MIBb, pass_id=78)
    assert "PEAK-BLOCK" not in caplog.text and HRm._M["alloc"] == 4800 * MIBb


def test_177_the_ask_prices_the_episodes_call_and_an_unmeasured_width_by_the_allocated_peak(monkeypatch):
    """Z1C81 boot 025329: "ASK sized 6023 MiB" for a decided "rows=512" (the booking: "prefill chunk (FORMHP-CHUNK-FIT need) 575"),
    the pass ran "pieces=[8, 8, 8]" -- 16384 rows a call: "PEAK-BLOCK: allocated peak 3069 MiB (the measure stood at 567) ... pool 0 ->
    3088 MiB", "VRAMLEDGER OOM ... tried 192 MiB with 55 MiB free". The ask is the 5090's CALL whatever was decided; a width the boot has not
    measured is priced by the allocated peak (it grows with the rows), the pool that was cut is the floor, outside the pool nothing grows."""
    monkeypatch.setenv(HR.HOST_WIDE_ENV, "8")
    monkeypatch.delenv(HR.CALL_PRICE_ENV, raising=False)
    with HR.block_scope():                                           # the warm-up episode measures one block a call (117)
        HR.episode_ready(1, 2048, layerbound=True)
        assert HR.note_block(2048, 0, 1278 * MIB, 567 * MIB, pass_id=1)
    HR.note_outside(1, 1070 * MIB)
    HR.episode_end(1)
    HR.episode_ready(2, 2048, layerbound=True)                       # measured now: 8 blocks a call from this READY on
    assert HR.host_wide_now() == 8 and HR.measured()[0] == 2048
    pool = int(567 * MIB * HR.ALLOC_OVER * 8)                        # 6078 MiB >= the 3088-4370 MiB the boots then measured at 16384 rows
    want = int(float(pool + 1070 * MIB) * (1.0 + HR.MARGIN_FRAC) + HR.MARGIN_MIB * MIB)
    assert HR.need_bytes(512) == (want, 16384), "a narrow DECIDED width is no price of the call"
    assert HR.need_bytes(11968) == (want, 16384) and HR.need_bytes(16384) == (want, 16384)
    assert 8000 * MIB < want < 8200 * MIB                            # the old line: (1278 + 1070) x 8 x 1.125 + 64 = 21 196 MiB at 16384 rows, 2705 at 512
    with HR.block_scope():                                           # the wide call ran: its measure is the price, no slope
        assert HR.note_block(16384, 0, 3088 * MIB, 3069 * MIB, pass_id=2)
    got = HR.need_bytes(512)
    assert got == (int(float(int(3069 * MIB * HR.ALLOC_OVER) + 1070 * MIB) * (1.0 + HR.MARGIN_FRAC) + HR.MARGIN_MIB * MIB), 16384)
    HR.episode_end(2)
    # the switch off: the decided rows and the old slope
    monkeypatch.setenv(HR.CALL_PRICE_ENV, "0")
    HR.reset_for_tests()
    with HR.block_scope():
        HR.episode_ready(1, 2048, layerbound=True)
        assert HR.note_block(2048, 0, 1278 * MIB, 567 * MIB, pass_id=1)
    HR.note_outside(1, 1070 * MIB)
    HR.episode_end(1)
    HR.episode_ready(2, 2048, layerbound=True)
    assert HR.need_bytes(512) == (int(float((1278 + 1070) * MIB) * (1.0 + HR.MARGIN_FRAC) + HR.MARGIN_MIB * MIB), 512)


def test_177_held_alias_cells_go_to_the_driver_at_the_stages_build(monkeypatch, caplog):
    """Z1C81 boot 025329: "ROOM-LAYOUT at the READY: ... room=12288 MiB alias_held=6686 MiB", 2032 MiB free, the wide pass out of memory --
    every good episode stood on a room without a hold. The arena's own ``alias_release`` (the KV grow's call) gives the cells back; refused
    for live pool blocks (Z1C82: nine of nine), today's kept pool and the unleased staging buffers go first and it is asked ONCE more (the
    KV grow's order); a hold that still stands makes THIS episode's host calls one block (179) -- never a refusal."""
    import logging

    import torch

    from flliper.srt import formhp_kv_elastic as KE
    from flliper.srt import formhp_pfpool as PP

    calls, order = [], []

    class Arena:
        held = 6686 * MIB
        busy = 0

        def alias_held_bytes(self):
            return self.held

        def alias_release(self, n):
            calls.append(int(n))
            order.append("alias")
            if self.busy > 0:
                self.busy -= 1
                return 0
            got = min(int(n), self.held)
            self.held -= got
            return got

    arena = Arena()
    monkeypatch.setattr(KE, "installed", lambda: types.SimpleNamespace(arena=arena))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (2277 * MIB, 32607 * MIB))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: order.append("empty"))
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda: [
        {"segment_pool_id": (0, 0), "blocks": [{"state": "active_allocated", "size": 5 * MIB}]},
        {"segment_pool_id": (0, 22), "blocks": [{"state": "active_allocated", "size": 64 * MIB, "requested_size": 61 * MIB}, {"state": "inactive", "size": 36 * MIB}]}])
    monkeypatch.setattr(PP, "_release_stage_buffers", lambda why, keep_credited=False: order.append(f"stage keep_credited={keep_credited}"))
    monkeypatch.setattr(PP, "release", lambda why="": order.append("pool") or 2690 * MIB)
    run = types.SimpleNamespace(episode=2, lb_sender=types.SimpleNamespace(form_wave=types.SimpleNamespace(device=types.SimpleNamespace(type="cuda"))))
    fw = run.lb_sender.form_wave
    EX.ALIAS_TO_DRIVER_STATS.update(calls=0, held_mib=0.0, freed_mib=0.0, refused=0)
    with caplog.at_level(logging.INFO):
        assert EX._alias_hold_to_driver(run, fw) == 6686 * MIB
    assert order == ["alias"] and "6686 MiB given back for real" in caplog.text, "free of live blocks: one call, the pool stays"
    assert EX._alias_hold_to_driver(run, fw) == 0 and calls == [6686 * MIB], "no hold: no call"
    # busy once: the staging buffers and the kept pool go, the cache goes to the driver, the release is asked once more
    arena.held, arena.busy = 6882 * MIB, 1
    del order[:]
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert EX._alias_hold_to_driver(run, fw) == 6882 * MIB
    assert order == ["alias", "stage keep_credited=False", "pool", "empty", "alias"] and "today's kept pool, 2690 MiB, went first" in caplog.text
    # busy twice: named with what is live, nothing raised -- and the READY that follows computes block by block
    arena.held, arena.busy = 6882 * MIB, 2
    caplog.clear()
    monkeypatch.setenv(HR.HOST_WIDE_ENV, "8")
    with HR.block_scope():
        HR.episode_ready(1, 2048, layerbound=True)
        assert HR.note_block(2048, 0, 1278 * MIB, 567 * MIB, pass_id=1)
    HR.episode_end(1)
    with caplog.at_level(logging.INFO):
        why = EX._wide_hold_verdict(run)
        HR.episode_ready(2, 2048, layerbound=True)
    assert "still HOLDS 6882 MiB" in why and "REFUSED twice" in caplog.text and "0.22: 1 block(s) 64 MiB [61.0]" in caplog.text
    assert "NARROW: one block a host call instead of 8" in caplog.text and HR.host_wide_now() == 1 and HR.need_bytes(16384)[1] == 2048
    HR.episode_end(2)
    HR.episode_ready(3, 2048, layerbound=True)                       # the verdict was this episode's: the next READY is the boot's again
    assert HR.host_wide_now() == 8
    HR.episode_end(3)
    arena.held, arena.busy = 512 * MIB, 2                            # a small hold is no reason
    assert EX._wide_hold_verdict(run) == ""
    arena.held, arena.busy = 6882 * MIB, 2
    monkeypatch.setenv(EX.WIDE_HOLD_NARROW_ENV, "0")
    assert EX._wide_hold_verdict(run) == ""
    monkeypatch.delenv(EX.WIDE_HOLD_NARROW_ENV)
    monkeypatch.setenv(EX.ALIAS_TO_DRIVER_ENV, "0")
    n = len(calls)
    assert EX._alias_hold_to_driver(run, fw) == 0 and len(calls) == n
    monkeypatch.delenv(EX.ALIAS_TO_DRIVER_ENV)
    assert EX._alias_hold_to_driver(run, types.SimpleNamespace(device=types.SimpleNamespace(type="cpu"))) == 0   # no card: nothing
    # ... and it runs in the go phase, before the stream block is built
    src = open(EX.__file__, encoding="utf-8").read()
    assert src.index("_wide_hold_verdict(self)") < src.index("_lb_stream_block(self)              # (52d)")


def test_178_a_long_requests_passes_carry_more_pieces(monkeypatch, caplog):
    """Reihe 56 (Z1C81): 124 801 tokens with 4 pieces a pass 29.2-33.3 s against today's 30.8-31.2 s, 206 478 tokens with 5 pieces 46.2 s
    against 52.2-53.4 s; 72 064 tokens gain nothing from a fourth piece. Without a set number the rest of the request decides, once."""
    import logging

    monkeypatch.delenv(HR.PIECES_ENV, raising=False)
    monkeypatch.delenv(HR.PIECES_BY_REST_ENV, raising=False)
    assert HR.pieces_for_rest(3, 190000) == 3, "no READY episode: the number it was given"
    HR.episode_ready(1, 2048, layerbound=True)
    with HR.block_scope():
        HR.note_block(2048, 0, 600 * MIB, 400 * MIB, pass_id=1)
    assert HR.pieces_for_rest(1, 190000) == 1, "one piece a pass (before the first stage pass ran) stays one"
    assert HR.pieces_for_rest(3, 55000) == 3 and HR._EP["auto_pieces"] == 3      # 72k: its rest is three pieces and the tail
    assert HR.pieces_for_rest(3, 190000) == 3, "decided once per episode"
    HR.episode_end(1)
    HR.episode_ready(2, 2048, layerbound=True)
    monkeypatch.setenv(HR.PASS_BLOCKS_MAX_ENV, "40")                 # the form up to (272): a pass of at most 40 blocks
    with caplog.at_level(logging.INFO):
        assert HR.pieces_for_rest(3, 108000) == 4                    # 125k
    assert "PIECES: 4 a pass instead of the cards' 3" in caplog.text
    assert HR.pieces_for_rest(3, 42000) == 4, "the episode's later passes keep it (the rows of the pass are capped by the rest anyway)"
    HR.episode_end(2)
    HR.episode_ready(3, 2048, layerbound=True)
    assert HR.pieces_for_rest(3, 190000) == 5                        # 206k; 5 pieces = 40 blocks = what one GO carried
    HR.episode_end(3)
    monkeypatch.delenv(HR.PASS_BLOCKS_MAX_ENV)
    HR.episode_ready(4, 2048, layerbound=True)
    assert HR.pieces_for_rest(5, 20000) == 5, "never below what the cards give"
    HR.episode_end(4)
    HR.episode_ready(5, 2048, layerbound=True)
    monkeypatch.setenv(HR.PIECES_ENV, "3")                            # a set number is the number
    assert HR.pieces_for_rest(3, 190000) == 3
    monkeypatch.delenv(HR.PIECES_ENV)
    monkeypatch.setenv(HR.PIECES_BY_REST_ENV, "0")
    assert HR.pieces_for_rest(3, 190000) == 3
    src = open(EX.__file__, encoding="utf-8").read()
    assert "pieces = int(_hr.pieces_for_rest(int(pieces), first_rem))" in src


def test_177d_the_hold_goes_in_the_seam_before_the_forward_of_a_due_ready(monkeypatch):
    """Z1C83 boot 041502: in the go phase -- inside the forward -- twelve of twelve releases were refused for ONE live block of that
    forward. The seam before the forward asks first (once per attempt and phase), and the release skips a range a live block cuts."""
    seen = []
    monkeypatch.setattr(EX, "_alias_hold_to_driver", lambda run, fw: seen.append((run.phase, fw.device.type)) or 4096 * MIB)
    run = types.SimpleNamespace(phase="plan", swap=types.SimpleNamespace(place=lambda: None), episode=3)
    monkeypatch.setitem(EX._EX, "ex", types.SimpleNamespace(run=run))
    assert EX._alias_hold_in_seam() == 0 and not seen, "an attempt that only plans has no READY due"
    run.phase = "lendopen"
    assert EX._alias_hold_in_seam() == 4096 * MIB and seen == [("lendopen", "cuda")]
    assert EX._alias_hold_in_seam() == 0 and len(seen) == 1, "once per phase"
    run.phase = "arm"
    assert EX._alias_hold_in_seam() == 4096 * MIB and len(seen) == 2
    monkeypatch.setenv(EX.ALIAS_TO_DRIVER_ENV, "0")
    run.phase = "go"
    assert EX._alias_hold_in_seam() == 0 and len(seen) == 2
    monkeypatch.delenv(EX.ALIAS_TO_DRIVER_ENV)
    monkeypatch.setitem(EX._EX, "ex", None)
    assert EX._alias_hold_in_seam() == 0
    src = open(EX.__file__, encoding="utf-8").read()
    body = src[src.index("def episode_pass_rows(decided: int, first_rem: Any, sched: Any = None, cap: int = 0)"):]
    assert body.index("_alias_hold_in_seam()") < body.index("small = _first_pass_small(")
    assert "arena.alias_release(int(n), skip_busy=True)" in src


def test_180_a_second_prefill_request_in_the_scheduler_is_not_alone(monkeypatch):
    """Z1C83: "WIDE-REFUSED rows=65384 cap=16384 requests=2 aborted" -- a wide pass was cut while a second request stood in the
    scheduler; both ended with 503. With more than one prefill request (the chunked one + the waiting queue) the pass is not alone."""
    monkeypatch.delenv(EX.ALONE_QUEUE_ENV, raising=False)
    one = types.SimpleNamespace(is_mixed_chunk=False, waiting_queue=[], chunked_req=object())
    assert EX._sched_alone(one) is True                              # the episode's request, mid-prefill
    assert EX._sched_alone(types.SimpleNamespace(is_mixed_chunk=False, waiting_queue=[object()], chunked_req=None)) is True   # ... or at its first pass
    two = types.SimpleNamespace(is_mixed_chunk=False, waiting_queue=[object()], chunked_req=object())
    n0 = EX._ALONE_STATS["queued"]
    assert EX._sched_alone(two) is False and EX._ALONE_STATS["queued"] == n0 + 1
    assert EX._sched_alone(types.SimpleNamespace(is_mixed_chunk=False, waiting_queue=[object(), object()], chunked_req=None)) is False
    assert EX._sched_alone(types.SimpleNamespace(is_mixed_chunk=False)) is True       # a scheduler without the fields: the check of before
    monkeypatch.setenv(EX.ALONE_QUEUE_ENV, "0")
    assert EX._sched_alone(two) is True


def test_181_the_allocated_part_of_the_host_extra_leaves_the_ask(monkeypatch):
    """Z1C84: "ASK sized 10131 MiB (... of it host extra 3214 MiB)" while the stream block (2816 MiB booked) stood allocated since
    the stage's build -- its bytes had left the free figure the ask is compared with. Measured at the build, per episode."""
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.delenv(HR.PHYS_ROOM_ENV, raising=False)
    vh.reset_for_tests()
    f, _ex = vt._room_fit(monkeypatch, transient_mib=5000)
    f.sample = (1000, 1)
    monkeypatch.setattr(cf, "_pf2b_host_extra", lambda: 3214 * MIB)
    monkeypatch.setattr(cf, "_pf2b_extra_running", lambda: True)
    monkeypatch.setattr(cf, "_kv_staging", lambda rows: 0)
    HR.note_extra_allocated(7, 2700 * MIB)                           # at the build, before the READY
    assert HR.extra_allocated() == 0, "no READY episode: nothing is taken off"
    HR.episode_ready(7, 2048, layerbound=True)
    _blocks([(2048, 562)], outside=[(1, 310)])
    block, _rows = HR.need_bytes(2048)
    assert HR.extra_allocated() == 2700 * MIB
    assert f._haus_need_raw(2048) == block + (3214 - 2700) * MIB
    HR.episode_end(7)
    HR.episode_ready(8, 2048, layerbound=True)                       # the next episode: the note was the other one's
    assert HR.extra_allocated() == 0 and f._haus_need_raw(2048) == block + 3214 * MIB
    HR.note_extra_allocated(8, 4000 * MIB)                           # more than the booked extra: never below the block's need
    assert f._haus_need_raw(2048) == block
    monkeypatch.setenv(HR.PHYS_ROOM_ENV, "0")
    assert f._haus_need_raw(2048) == block + 3214 * MIB
    HR.episode_end(8)
    vh.reset_for_tests()
    src = open(EX.__file__, encoding="utf-8").read()
    assert "_hr_x.note_extra_allocated(int(run.episode), _took)" in src


def test_182_a_wide_host_call_runs_only_when_the_card_has_its_bytes(monkeypatch, caplog):
    """Z1C84: "grund=fits" on paper, 3457 MiB at the driver, the wide call cut "pool 0 -> 3290 MiB" -- OOM, the server gone.
    At the seam, after the room was lent: free above the hard line + the kept pool's free bytes against the call's measured take; short =
    one block a call from here (never an OOM, never a refusal). (184): calibrated on the boots that ran -- Z1C85's first form narrowed all
    13 wide episodes (the kept pool counted 0, the take x 1.34)."""
    import logging

    import torch

    from flliper.srt import formhp_pfpool as PP

    monkeypatch.setenv(HR.HOST_WIDE_ENV, "8")
    monkeypatch.delenv(EX.CALL_GUARD_ENV, raising=False)
    monkeypatch.delenv(HR.PIECE_ENV, raising=False)
    free, kept = [3457 * MIB], [460 * MIB]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (free[0], 32607 * MIB))
    monkeypatch.setattr(PP, "kept_free_bytes", lambda: kept[0])
    monkeypatch.setattr(PP, "kept_whole_free_bytes", lambda: 0)      # expandable segments: no segment is wholly free
    with HR.block_scope():                                           # the boot's first episode measured one block a call
        HR.episode_ready(1, 2048, layerbound=True)
        assert HR.note_block(2048, 0, 998 * MIB, 448 * MIB, pass_id=1)
    HR.note_outside(1, 1090 * MIB)
    HR.episode_end(1)
    assert EX._wide_call_guard(49152) is False, "no READY episode: nothing to guard"
    HR.episode_ready(2, 2048, layerbound=True)
    assert HR.host_wide_now() == 8 and HR.call_rows_of(49152) == 16384 and HR.call_rows_of(6000) == 6000 and HR.call_rows_of(100) == 2048
    need = HR.call_fit_bytes(16384)
    assert need == int(448 * MIB * HR.GUARD_OVER * 8) + 1090 * MIB   # 3942 + 1090 = 5032 MiB: the peak in proportion, outside as measured
    with caplog.at_level(logging.INFO):
        assert EX._wide_call_guard(49152) is True                    # Z1C84: 3457 - 400 + 460 = 3517 < 5032
    assert "NARROW (pass): one block a host call from here instead of 8" in caplog.text and "takes 5032 MiB" in caplog.text
    assert HR.host_wide_now() == 1 and EX._wide_call_guard(49152) is False, "narrow already: once"
    HR.episode_end(2)
    HR.episode_ready(3, 2048, layerbound=True)                       # Reihe 57's first wide pass: 9823 MiB free
    free[0] = 9823 * MIB
    assert EX._wide_call_guard(49152) is False and HR.host_wide_now() == 8
    with HR.block_scope():                                           # the wide call ran: its measure
        assert HR.note_block(16384, 0, 3952 * MIB, 3261 * MIB, pass_id=2)
    assert HR.call_fit_bytes(16384) == int(3261 * MIB * HR.GUARD_OVER) + 1090 * MIB          # 4677 MiB
    assert HR.call_fit_bytes(8384) == int(3261 * MIB * HR.GUARD_OVER * 8384 / 16384) + 1090 * MIB   # a narrower last call: in proportion
    # the boots that ran every wide pass (26 of them): driver-free - 400 + the kept pool's free bytes stood at 4701-4953 MiB
    free[0], kept[0] = 1121 * MIB, 3980 * MIB                        # Z1C81 015958, the tightest: 721 + 3980 = 4701
    assert EX._wide_call_guard(49152) is False and HR.host_wide_now() == 8
    free[0], kept[0] = 1781 * MIB, 3980 * MIB                        # Z1C85: narrowed by the first form ("kept pass pool 0 MiB wholly free")
    assert EX._wide_call_guard(49152) is False
    free[0], kept[0] = 5625 * MIB, 0                                 # Z1C85, the pool already gone to the driver: 5225 MiB
    assert EX._wide_call_guard(49152) is False
    free[0], kept[0] = 1425 * MIB, 3134 * MIB                        # a last pass of 8384 rows
    assert EX._wide_call_guard(8384) is False and HR.host_wide_now() == 8
    HR.episode_end(3)
    HR.episode_ready(4, 4096, layerbound=True)                       # a 206k episode: 8 blocks of 4096 rows a call are still ONE piece of 16384
    assert HR.call_rows_of(81920) == 16384 and HR.need_bytes(512)[1] == 16384
    free[0], kept[0] = 5307 * MIB, 0                                 # Z1C85: "a host call of 32768 rows takes 9643 MiB" narrowed it
    assert EX._wide_call_guard(81920) is False and HR.host_wide_now() == 8
    free[0], kept[0] = 900 * MIB, 0
    monkeypatch.setenv(EX.CALL_GUARD_ENV, "0")
    assert EX._wide_call_guard(49152) is False and HR.host_wide_now() == 8
    monkeypatch.delenv(EX.CALL_GUARD_ENV)
    assert EX._wide_call_guard(49152) is True and HR.host_wide_now() == 1
    HR.episode_end(4)
    src = open(EX.__file__, encoding="utf-8").read()
    assert "_wide_call_guard(rows)             # (182)" in src


def test_186_the_requests_first_room_decision_asks_the_episodes_peak(monkeypatch, caplog):
    """Z1C85: "need=7887 ... grant room 1564->9984" at the request's first pass, the episode planned behind it; inside the booked
    episode a growth is "booked only". Whether the planner's host need rode in that first ask was timing: 12 160 MiB (Reihe 56 / 57), 9984
    (Z1C85, BLOCK-LOW every second episode), 7680 (Z1C84, dead). While the gate has an episode open and it is not READY, the ask is at
    least the episode's peak."""
    import logging

    from flliper.srt import formhp_pf2b_lbswap as LS

    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.setenv(HR.HOST_WIDE_ENV, "8")
    monkeypatch.delenv(HR.PHYS_ROOM_ENV, raising=False)
    monkeypatch.delenv(HR.PIECE_ENV, raising=False)
    vh.reset_for_tests()
    f, _ex = vt._room_fit(monkeypatch, transient_mib=5000)
    f.sample = (1000, 1)
    monkeypatch.setattr(cf, "_pf2b_host_extra", lambda: 0)
    monkeypatch.setattr(cf, "_pf2b_extra_running", lambda: False)
    monkeypatch.setattr(cf, "_kv_staging", lambda rows: 0)
    monkeypatch.setattr(LS, "host_stream_mib", lambda: 2816.0)
    monkeypatch.setenv(HR.EPISODE_FLOOR_ENV, "1")                    # (186b) the floor's own switch (default off since Z1C88)
    monkeypatch.delenv(HR.EPISODE_RESIDUAL_ENV, raising=False)
    monkeypatch.setitem(cf.PF2B_HAUS_EP, "ep", None)
    cf.LONGREST_EP.pop("pf2b", None)
    today = f._haus_need_raw(16384)
    assert HR.episode_floor_bytes(2816.0) == 0, "nothing measured: no floor (the boot's first episode computes block by block)"
    with HR.block_scope():
        HR.episode_ready(1, 2048, layerbound=True)
        assert HR.note_block(16384, 0, 3952 * MIB, 3261 * MIB, pass_id=1)
    HR.note_outside(1, 904 * MIB)
    HR.episode_end(1)
    floor = HR.episode_floor_bytes(2816.0)
    wide = int(float(int(3261 * MIB * HR.ALLOC_OVER) + 904 * MIB) * (1.0 + HR.MARGIN_FRAC) + HR.MARGIN_MIB * MIB)
    assert floor == wide + (2816 + HR.EPISODE_REGION_MIB + HR.EPISODE_RESIDUAL_MIB) * MIB and 11000 * MIB < floor < 11600 * MIB
    assert f._haus_need_raw(16384) == today, "no episode open at the gate: today's ask"
    gate_ep = object()
    monkeypatch.setitem(cf.PF2B_HAUS_EP, "ep", gate_ep)
    with caplog.at_level(logging.INFO):
        assert f._haus_need_raw(16384) == max(today, floor) == floor
        assert f._haus_need_raw(8192) == floor
    assert caplog.text.count("EPISODE-FLOOR: the request's room is asked at") == 1, "said once per episode"
    monkeypatch.setenv(HR.PHYS_ROOM_ENV, "0")
    assert f._haus_need_raw(16384) == today
    monkeypatch.delenv(HR.PHYS_ROOM_ENV)
    # (186b) Z1C88: the floor at 11.3 GiB made the room 12 288 MiB, BLOCK-LOW 0 -- and 206k 58.5-62.4 s (46.7-51.7): the residual is a knob,
    # the floor is off unless a run sets it
    monkeypatch.setenv(HR.EPISODE_RESIDUAL_ENV, "0")
    assert HR.episode_floor_bytes(2816.0) == wide + (2816 + HR.EPISODE_REGION_MIB) * MIB
    monkeypatch.setenv(HR.EPISODE_RESIDUAL_ENV, "1024")
    assert HR.episode_floor_bytes(2816.0) == wide + (2816 + HR.EPISODE_REGION_MIB + 1024) * MIB
    monkeypatch.delenv(HR.EPISODE_RESIDUAL_ENV)
    monkeypatch.delenv(HR.EPISODE_FLOOR_ENV)
    assert HR.episode_floor_bytes(2816.0) == 0 and f._haus_need_raw(16384) == today, "default: no floor"
    monkeypatch.setenv(HR.EPISODE_FLOOR_ENV, "1")
    monkeypatch.setenv(HR.HOST_WIDE_ENV, "1")                        # one block a call: no wide call to make room for
    assert f._haus_need_raw(16384) == today
    monkeypatch.setitem(cf.PF2B_HAUS_EP, "ep", None)
    vh.reset_for_tests()


def test_189_a_boot_starts_with_the_measured_price_of_a_wide_call(monkeypatch):
    """(117): the boot's first episode computes one block a call until a block is measured -- the 53-59 s of every boot's warm-up request
    (72 064 tokens; a wide episode 21-23 s). Unforced, the boot's first long request would pay it. The price of a 16 384-row call is the
    same in every boot of this rig ("measured=5440 MiB at <= 16384 rows (pool 4370 [...] + outside 1070)"): the boot starts with it."""
    monkeypatch.setenv(HR.HOST_WIDE_ENV, "8")
    monkeypatch.delenv(HR.PIECE_ENV, raising=False)
    assert HR.measured() is None and HR.host_wide_now() == 1, "the unit tests' default (conftest): no seed"
    monkeypatch.setenv(HR.MEASURE_SEED_ENV, "1")
    assert HR.seeded() and HR.measured() == (16384, 4370 * MIB, 1070 * MIB) and "SEED 5440 MiB at <= 16384 rows" in HR.line_text()
    assert HR.host_wide_now() == 8
    HR.episode_ready(1, 2048, layerbound=True)                       # the boot's FIRST episode: wide calls, sized and guarded
    assert HR.host_wide_now() == 8 and HR.call_rows_of(49152) == 16384
    assert HR.need_bytes(512) == (int(float((4370 + 1070) * MIB) * (1.0 + HR.MARGIN_FRAC) + HR.MARGIN_MIB * MIB), 16384)
    assert HR.call_fit_bytes(16384) == int(3261 * MIB * HR.GUARD_OVER) + 1070 * MIB
    with HR.block_scope():                                           # its first block ran: the boot's own measure from here
        assert HR.note_block(16384, 0, 3600 * MIB, 3100 * MIB, pass_id=1)
    HR.note_outside(1, 900 * MIB)
    # (331)/(333) the outside part is never below the floor (768 MiB): this block's 900 MiB stand above it, as before
    assert not HR.seeded() and HR.measured() == (16384, int(3100 * MIB * HR.ALLOC_OVER), 900 * MIB) and "SEED" not in HR.line_text()
    HR.episode_end(1)


def test_331_the_measures_outside_part_is_never_below_the_floor(monkeypatch):
    """formhp-pf2b-outsidefloor-1129 (331) / (333): Z1D91, "measured=4890 ... + outside 0" after the boot's first episode,
    "outside 6 / 44" over three 125k requests, "outside 722" with the first 206k request -- and episode 3 in a room sized by the early
    figure at "free_at_peak=475". A floor (768 MiB: the first 206k request's need, to the slot level) stands from the first block on; a
    larger figure of this boot stands above it; the seed's 1070 was three levels too much (Z1D92: rooms of 10 752 MiB, every request
    0.5-1 s slower); without the seed (the unit tests' default) or with the switch off nothing is added."""
    monkeypatch.setenv(HR.HOST_WIDE_ENV, "8")
    monkeypatch.delenv(HR.PIECE_ENV, raising=False)
    monkeypatch.delenv(HR.OUTSIDE_FLOOR_ENV, raising=False)
    monkeypatch.setenv(HR.MEASURE_SEED_ENV, "1")
    HR.reset_for_tests()
    assert HR.OUTSIDE_FLOOR_MIB == 768 and HR.outside_floor_bytes() == 768 * MIB
    HR.episode_ready(1, 2048, layerbound=True)
    with HR.block_scope():                                           # the warm-up's first block: its pass took nothing outside its pool
        assert HR.note_block(16384, 0, 4890 * MIB, 3262 * MIB, pass_id=1)
    HR.note_outside(1, 0)
    assert HR.measured() == (16384, 4890 * MIB, 768 * MIB)
    txt = HR.line_text()
    assert "5658 MiB at <= 16384 rows" in txt and "outside 768 [the floor of (331); this boot's blocks took 0 so far]" in txt
    # the room decision of episode 3 of Z1D91 with that need: the lack is two slot levels, not one ("6912 -> 7680 MiB" then)
    slot = 768 * MIB
    free = (3275 + 1908) * MIB
    room, need = HR.block_room(6912 * MIB, free, 1024 * MIB, slot)
    assert need == 5658 * MIB and room == (6912 + 2 * 768) * MIB
    monkeypatch.setenv(HR.OUTSIDE_FLOOR_ENV, "1070")                 # a number = that many MiB (the seed's figure: three levels, Z1D92)
    room1, need1 = HR.block_room(6912 * MIB, free, 1024 * MIB, slot)
    assert need1 == 5960 * MIB and room1 == (6912 + 3 * 768) * MIB
    monkeypatch.setenv(HR.OUTSIDE_FLOOR_ENV, "0")
    room0, need0 = HR.block_room(6912 * MIB, free, 1024 * MIB, slot)
    assert need0 == 4890 * MIB and room0 == (6912 + 768) * MIB, "the decision of before"
    monkeypatch.setenv(HR.OUTSIDE_FLOOR_ENV, "1")                    # 1 = on, the default floor (not one MiB)
    assert HR.outside_floor_bytes() == 768 * MIB
    monkeypatch.delenv(HR.OUTSIDE_FLOOR_ENV, raising=False)
    with HR.block_scope():                                           # a block of this boot that took MORE outside: its figure stands
        assert HR.note_block(16384, 4890 * MIB, 4890 * MIB, 3262 * MIB, pass_id=2)
    HR.note_outside(2, 1326 * MIB)
    assert HR.measured() == (16384, 4890 * MIB, 1326 * MIB) and "the floor of (331)" not in HR.line_text()
    HR.episode_end(1)
    monkeypatch.setenv(HR.MEASURE_SEED_ENV, "0")                     # no seed: no floor (the boot's own measure alone)
    assert HR.outside_floor_bytes() == 0 and HR.measured() == (16384, 4890 * MIB, 1326 * MIB)


def test_219_the_ready_episode_says_what_its_last_stage_pass_ran_with(monkeypatch):
    """formhp-pf2b-roomkeep-1125: between a stage pass that came home and the start of the next one the episode holds that pass's need (the next ask's
    ``covered_mib``); before the first pass, inside a running pass, after the episode and with the switch off it holds nothing."""
    import inspect

    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_pf2b_exec as EX

    monkeypatch.delenv(HR.ROOM_KEEP_ENV, raising=False)
    monkeypatch.delenv(HR.ENV, raising=False)
    HR.reset_for_tests()
    assert HR.covered_bytes() == 0
    HR.note_pass_ran()                                           # no READY episode: nothing is noted
    assert HR.covered_bytes() == 0
    HR.episode_ready(7, 2048, True)
    HR.note_ask(6742 << 20, 9421 << 20, 3094 << 20)
    assert HR.covered_bytes() == 0, "an ask is no pass that ran"
    HR.note_pass_begin()
    assert HR.covered_bytes() == 0
    HR.note_pass_ran()
    assert HR.covered_bytes() == 6742 << 20
    HR.note_ask(6743 << 20, 9421 << 20, 3094 << 20)              # the next pass's asks (two of them at the device): still what RAN
    assert HR.covered_bytes() == 6742 << 20
    monkeypatch.setenv(HR.ROOM_KEEP_ENV, "0")
    assert HR.covered_bytes() == 0
    monkeypatch.delenv(HR.ROOM_KEEP_ENV)
    HR.note_pass_begin()                                         # the next stage pass runs: its own asks are behind it
    assert HR.covered_bytes() == 0
    HR.note_pass_ran()
    assert HR.covered_bytes() == 6743 << 20
    HR.episode_end(7)
    assert HR.covered_bytes() == 0
    HR.episode_ready(8, 2048, True)
    assert HR.covered_bytes() == 0, "the next episode holds nothing of the one before"
    HR.episode_end(8)
    # the seams: the executor notes the start behind the GO and the end only where the pass came home (not on the abort paths), the ask carries it
    src = inspect.getsource(EX)
    i_went, i_begin = src.index("        run.went = True\n        run.current_pb = pb"), src.index("_room_keep_note(False)")
    i_ran, i_count = src.index("_room_keep_note(True)"), src.index('        run.clock["passes"] += 1')
    i_abort = src.index("return self._abort_pass(run, fb, pb.pass_no,", i_begin)
    assert i_went < i_begin < i_abort < i_ran < i_count and src.count("_room_keep_note(True)") == 1
    assert "covered_mib=_pf2b_covered() / MIB" in inspect.getsource(cf)
    assert cf._pf2b_covered() == 0


def test_222a_the_last_episodes_sized_need_is_what_a_prepared_one_is_expected_to_ask(monkeypatch):
    """(222a) ``expected_room_bytes``: 0 until an episode of this boot ended, then its sized need ("END asks=.. sized_mib=.."); the chunk fit's cap is that
    figure only while an attempt is being PREPARED (not READY: (219)'s case), and the switch turns it off."""
    import sys
    import types

    from flliper.srt import formhp_chunk_fit as CF
    from flliper.srt import formhp_pf2b_hostroom as HR

    HR.reset_for_tests()
    monkeypatch.delenv(HR.PREP_ROOM_ENV, raising=False)
    assert HR.expected_room_bytes() == 0
    HR._LIVE.update(episode=7, width=2048)
    HR._EP["need"] = 6806 << 20
    HR.episode_end(7)
    assert HR.expected_room_bytes() == 6806 << 20 and HR.live_width() == 0
    ex = types.SimpleNamespace(attempt_in_prep=lambda: True)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_pf2b_exec", ex)
    assert CF._pf2b_prep_cap() == 6806 << 20
    ex.attempt_in_prep = lambda: False                                   # no attempt: today's pass sizes its room as before
    assert CF._pf2b_prep_cap() == 0
    ex.attempt_in_prep = lambda: True
    HR._LIVE.update(episode=8, width=2048)                               # READY: the episode's own passes ask ((219)), no cap
    assert CF._pf2b_prep_cap() == 0
    HR._LIVE.update(episode=0, width=0)
    monkeypatch.setenv(HR.PREP_ROOM_ENV, "0")
    assert HR.expected_room_bytes() == 0 and CF._pf2b_prep_cap() == 0
    HR.reset_for_tests()


def test_272_a_pass_carries_up_to_64_blocks_and_a_long_rest_goes_into_as_few_passes_as_that_allows(monkeypatch):
    """Z1D62 (4b1a4df8cc), 206k tokens, five cards: 40 + 40 + 19 blocks = 34.55 s, 13 + 40 + 40 + 6 = 36.97 s -- every stage pass
    begins with the 5090's first piece (1.7-1.9 s) while the stage cards stand; the GO of 1024 cells ended a pass at 40 blocks."""
    from flliper.srt import formhp_pf2b_order as OR
    from flliper.srt.layers.moe import formhp_control as FC

    monkeypatch.delenv(HR.PIECES_ENV, raising=False)
    monkeypatch.delenv(HR.PIECES_BY_REST_ENV, raising=False)
    monkeypatch.setenv(HR.PASS_BLOCKS_MAX_ENV, "64")                 # (272)'s form; (339) carries 128 by default (its own test below)
    monkeypatch.setitem(HR._CHAN, "cells", 0)
    assert HR.GO_BLOCKS_272 == 64 and HR.go_blocks_max() == 64
    assert HR.GO_BLOCK_CELLS == OR.BLOCK_CELLS
    # (272b) the channel a Form B host boots with: EXCHANGE_KW's cells raised to the KV elastic's record size -- a GO of 64 blocks is a
    # sixth of it. Z1D65 (2798335239): I had taken the classic 1024 for the channel, raised it to 1536 and capped the elastic's
    # records at 1024 -- "ElasticRefused: 2072 cells exceed one control record (1024)" at every room lend, every pass 64 rows wide. Neither
    # constant is touched now.
    from flliper.srt import formhp_kv_elastic as KE

    assert FC.DEFAULT_MAX_CELLS == 1024 and KE.MAX_CELLS == 8192
    assert not hasattr(KE, "_record_cells") and not hasattr(FC, "SWAP_RECORD_CELLS")
    assert HR.note_channel_cells(KE.MAX_CELLS) == (8192 - 17) // 22 == 371 and HR.go_blocks_max() == 64
    # a boot whose channel is the classic one (no KV elastic): the pass is held to what ONE GO of it carries -- never a GO the executor refuses
    assert HR.note_channel_cells(FC.DEFAULT_MAX_CELLS) == 45 and HR.go_blocks_max() == 45
    assert 1 + 45 * OR.BLOCK_CELLS + HR.GO_LOGIT_CELLS <= FC.DEFAULT_MAX_CELLS
    assert HR.note_channel_cells(None) == 0 and HR.go_blocks_max() == 64          # unknown: no bound from here
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    assert HR.GO_BLOCKS_MAX <= C1.PF_MAX_BLOCKS, "the V100 stage's metadata ring holds a pass's blocks"

    def pieces(ep, rest):
        HR.episode_ready(ep, 2048, layerbound=True)
        with HR.block_scope():
            HR.note_block(2048, 0, 600 * MIB, 400 * MIB, pass_id=ep)
        try:
            return HR.pieces_for_rest(5, rest)
        finally:
            HR.episode_end(ep)

    assert pieces(11, 63736) == 5                # 72k: its rest is below 4 pieces -- the cards' count (one pass anyway)
    assert pieces(12, 120704) == 8               # 125k: 59 blocks = 7.4 pieces -> 8 pieces = ONE pass (was 40 + 19 blocks)
    assert pieces(13, 202382) == 8               # 206k: the pass's cap, 64 blocks -> 64 + 35 (was 40 + 40 + 19)
    # the rows of such a pass: whole blocks up to 64
    HR.episode_ready(14, 2048, layerbound=True)
    with HR.block_scope():
        HR.note_block(2048, 0, 600 * MIB, 400 * MIB, pass_id=14)
    try:
        assert HR.episode_pass_rows(16384, 202382, 16384, True, pieces=8, rest_ok=False) == 64 * 2048
        assert HR.episode_pass_rows(16384, 120704, 16384, True, pieces=8, rest_ok=True) == 120704          # the forced test's rest in one pass
        assert HR.episode_pass_rows(16384, 120704, 16384, True, pieces=8, rest_ok=False) == 58 * 2048     # a natural pass: whole blocks below the rest
        monkeypatch.setenv(HR.PASS_BLOCKS_MAX_ENV, "40")                                                   # the switch file: the form before
        assert HR.go_blocks_max() == 40 and HR.episode_pass_rows(16384, 202382, 16384, True, pieces=8, rest_ok=False) == 40 * 2048
        monkeypatch.setenv(HR.PASS_BLOCKS_MAX_ENV, "500")
        assert HR.go_blocks_max() == HR.GO_BLOCKS_MAX == 128, "never above what the GO carries"
        monkeypatch.setenv(HR.PASS_BLOCKS_MAX_ENV, "x")
        assert HR.go_blocks_max() == 128
    finally:
        HR.episode_end(14)


def test_339_a_pass_carries_up_to_128_blocks_a_206k_request_is_one_stage_pass(monkeypatch):
    """Z1D93 / Z1D95, 206 478 tokens = 60 + 39 blocks: the second pass's 39 blocks took 12.3-13.3 s (320-340 ms a block where the chain runs at
    216) -- the 5090's first piece and the chain's last piece are paid once per pass."""
    from flliper.srt import formhp_kv_elastic as KE
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    monkeypatch.delenv(HR.PIECES_ENV, raising=False)
    monkeypatch.delenv(HR.PIECES_BY_REST_ENV, raising=False)
    monkeypatch.delenv(HR.PASS_BLOCKS_MAX_ENV, raising=False)
    monkeypatch.setitem(HR._CHAN, "cells", 0)
    assert HR.GO_BLOCKS_MAX == 128 and HR.go_blocks_max() == 128
    assert HR.GO_BLOCKS_MAX <= C1.PF_MAX_BLOCKS, "the V100 stage's metadata ring holds a pass's blocks"
    assert HR.note_channel_cells(KE.MAX_CELLS) == 371 and HR.go_blocks_max() == 128, "a GO of 128 blocks is 2833 of the channel's 8192 cells"
    assert 1 + 128 * HR.GO_BLOCK_CELLS + HR.GO_LOGIT_CELLS <= KE.MAX_CELLS
    monkeypatch.setitem(HR._CHAN, "cells", 0)

    def pieces(ep, rest):
        HR.episode_ready(ep, 2048, layerbound=True)
        with HR.block_scope():
            HR.note_block(2048, 0, 600 * MIB, 400 * MIB, pass_id=ep)
        try:
            return HR.pieces_for_rest(5, rest)
        finally:
            HR.episode_end(ep)

    monkeypatch.setenv(HR.PIECE_ENV, "24576")                        # the operation's 12-block pieces
    assert pieces(21, 120704) == 5                                   # 125k: 59 blocks = 4.9 pieces -> 5, one pass (as before)
    assert pieces(22, 202382) == 9                                   # 206k: 99 blocks = 8.2 pieces -> 9 pieces = ONE pass (was 5 + 4 in two)
    assert pieces(23, 262144) == 10                                  # the stage's fixed prefix: the pass's cap, 128 blocks = 10 pieces of 12
    HR.episode_ready(24, 2048, layerbound=True)
    with HR.block_scope():
        HR.note_block(2048, 0, 600 * MIB, 400 * MIB, pass_id=24)
    try:
        assert HR.episode_pass_rows(16384, 202382, 16384, True, pieces=9, rest_ok=False) == 98 * 2048       # whole blocks below the rest, ONE pass
        assert HR.episode_pass_rows(16384, 202382, 16384, True, pieces=9, rest_ok=True) == 202382
        monkeypatch.setenv(HR.PASS_BLOCKS_MAX_ENV, "64")                                                     # the switch file: two passes, as before
        assert HR.episode_pass_rows(16384, 202382, 16384, True, pieces=9, rest_ok=False) == 64 * 2048
    finally:
        HR.episode_end(24)
