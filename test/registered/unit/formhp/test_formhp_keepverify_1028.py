# SPDX-License-Identifier: Apache-2.0
"""formhp-keepverify-1028: the chunk room's hand-back keeps what physically runs beside the decode right after it.

formb130 (e4be11ce3, boot_weg2_dkrnfnvfp4bbar1sw310280511_e4be11ce3f_1028_051139.D.log, TP0 = 5090, 6 qwen agents T>0):
* line 34143 "FORMHP-KVELASTIC shrink ... arena_mib=+3382.0" and line 34145 "FORMHP-CHUNK-ROOM host expert slots give
  566 MiB (was 3941) ... partial: card free 4369 MiB pays 3375 of 3941 MiB; keeps 912 = line 400 + decode cache 512 MiB" --
  the decode cache 512 is the cap SWAP_DECODE_RESERVE_MIB (the general cache read after a PREFILL is GBs), not a measurement;
* line 34148 "keep 566 MiB ...: card free 360 MiB - keep 745 (line 400 + decode cache 345; near-OOM 400, swap staging booked
  256)" -- the decode round, the async fill and swap job 1468's staging drew on the same 912 MiB;
* line 34150 "FORMHP-SWAP DISABLED (state staging_down, job 1468): OutOfMemoryError ... Tried to allocate 152.00 MiB ... 63.06
  MiB is free" -- the job's conversion batch was sized at the job start, before the 3382 MiB map-back;
* line 34196 scheduler dead: "Tried to allocate 46.00 MiB" in dflash_utils.build_dflash_verify_target_probs
  (torch.zeros_like(scaled_logits)) = 6 seats x 8 verify rows x 248320 vocab x 4 B -- the T>0 sampling verify.

Pinned: the keep books the sampling verify (geometry) and the swap staging room on top of near-OOM + the decode cache; the
fill leaves them free; a staging unit re-sizes to the room it has NOW; every switch can restore the formb130 form.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
SEATS, ROWS, VOCAB = 6, 8, 248320  # formb130: max_running_requests=6, speculative_num_draft_tokens=8, Qwen3.8 vocab
PER_COPY = SEATS * ROWS * VOCAB * 4  # the 46 MiB torch.zeros_like formb130 died on (45.47 MiB, allocator-rounded to 46)
SWITCHES = ("FLLIPER_FORMHP_HANDBACK_KEEP_VERIFY", "FLLIPER_FORMHP_HANDBACK_KEEP_STAGE", "FLLIPER_FORMHP_FILL_KEEP_SIDE",
            "FLLIPER_FORMHP_SWAP_UNIT_RESIZE", "FLLIPER_FORMHP_SWAP_STAGE_BOOK_MIB")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_kv_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SF = _sibling("test_formhp_swapfast_1027")  # the fake driver-free card + a real give_back_fit on a fake arena


@pytest.fixture(autouse=True)
def _geom(monkeypatch):
    for k in SWITCHES:
        monkeypatch.delenv(k, raising=False)
    old = dict(cf._VERIFY_GEOM)
    cf.set_decode_verify_geometry(SEATS, ROWS, VOCAB)
    ke.install(None)
    yield
    cf._VERIFY_GEOM.update(old)
    ke.install(None)


# ---------------------------------------------------------------------------------------------------------------------------
# 1. the geometry
# ---------------------------------------------------------------------------------------------------------------------------
def test_verify_booking_is_the_geometry_of_the_allocation_formb130_died_on():
    assert -(-PER_COPY // (2 * MIB)) * 2 == 46  # "Tried to allocate 46.00 MiB": one [48, 248320] fp32 copy
    assert cf.decode_verify_bytes() == PER_COPY * cf.VERIFY_PROB_COPIES
    assert cf.decode_verify_bytes() // MIB == 136
    cf.set_decode_verify_geometry(0, 0, 0)
    assert cf.decode_verify_bytes() == 0  # unknown geometry books nothing


def test_keep_parts_at_bs6_block8():
    p = cf.handback_keep_parts(3010 * MIB)  # PDFLIP-GRAPH-POOL general_cache_mib=3010 before the give-back
    assert p["line"] == cf.NEAR_OOM_MIB * MIB
    assert p["regrow"] == SC.SWAP_DECODE_RESERVE_MIB * MIB  # the cap, not a decode measurement
    assert p["verify"] == PER_COPY * 3 and p["stage"] == SC.swap_stage_book_mib() * MIB == 256 * MIB
    assert p["keep"] == p["line"] + p["regrow"] + p["verify"] + p["stage"]
    assert p["keep"] // MIB == 400 + 512 + 136 + 256
    keep, line, regrow = cf.handback_keep_bytes(3010 * MIB)
    assert (keep, line, regrow) == (p["keep"], p["line"], p["regrow"])


def test_block16_books_twice_the_rows():
    cf.set_decode_verify_geometry(6, 16, VOCAB)
    assert cf.decode_verify_bytes() // MIB == 272


# ---------------------------------------------------------------------------------------------------------------------------
# 2. the formb130 hand-back, replayed on the fake card
# ---------------------------------------------------------------------------------------------------------------------------
def _hand_back(monkeypatch):
    """3941 MiB lent, card free 4369 MiB after the empty_cache (general cache 3010 MiB before it), a decode waits."""
    card = SF._Card(free_mib=4369 - 3010, general_cache_mib=3010)
    ex = SF._elastic(card, transient_mib=3941)
    ex.handback_start = lambda why: None  # the hand-back record is test_formhp_handback_1027's; here only the keep
    ex.handback_check = lambda now=None: None
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(cf, "room_linger_s", lambda: 0.0)
    monkeypatch.setattr(cf, "_host_general_cache", lambda: card.gc)
    monkeypatch.setattr(SC, "_corridor_floor_bytes", lambda: 1104 * MIB)
    monkeypatch.setitem(sys.modules, "torch", card.torch_stub())
    f = cf.ChunkFit(16384, 64)
    f._avail = card.free
    f.room(16384, 0, decode_live=True, long_queued=False)
    return card, ex


def _after_side_consumers(card) -> int:
    """Driver-free MiB once the three consumers that run beside the decode right after the hand-back took their share: the
    decode's cache back (the 512 MiB the keep promises), the T>0 sampling verify (3 dense copies) and the swap staging's booked
    room (256 MiB, SWAP_HARD_MIB holds at 512 driver-free for the staging itself)."""
    return (card.free - SC.SWAP_DECODE_RESERVE_MIB * MIB - PER_COPY * cf.VERIFY_PROB_COPIES
            - SC.swap_stage_book_mib() * MIB) // MIB


def test_repro_formb130_the_hand_back_leaves_room_for_the_decode_verify_and_the_staging(monkeypatch):
    card, ex = _hand_back(monkeypatch)
    left = _after_side_consumers(card)
    # formb130: 912 MiB kept (+ < 1 granule) -> 912 - 512 - 136 - 256 = 8 MiB, below near-OOM: the staging's 152 MiB and the
    # verify's 46 MiB died there. With the bookings the near-OOM line holds.
    assert left >= cf.NEAR_OOM_MIB, (card.free // MIB, left)
    assert ex.transient > 566 * MIB  # the price: what the card lacks for them stays lent (owed, named), not a corridor target


def test_before_the_fix_the_same_hand_back_left_less_than_near_oom(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_KEEP_VERIFY", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_KEEP_STAGE", "0")
    card, ex = _hand_back(monkeypatch)
    assert _after_side_consumers(card) < cf.NEAR_OOM_MIB  # the formb130 keep (near-OOM + decode cache)
    assert card.free // MIB < 912 + SF.LEVEL // MIB + 1


def test_the_log_names_every_part(monkeypatch, caplog):
    import logging

    with caplog.at_level(logging.INFO, logger=cf.logger.name):
        _hand_back(monkeypatch)
    assert "keeps 1304 = line 400 + decode cache 512 MiB + sampling verify 136 [6 seats x 8 rows x 248320 vocab x 4 B x 3]" \
           " + swap staging 256 MiB" in caplog.text, caplog.text


# ---------------------------------------------------------------------------------------------------------------------------
# 3. the async fill leaves the side bookings free
# ---------------------------------------------------------------------------------------------------------------------------
def _fill_fit(monkeypatch, free_mib, batch=16):
    ex = ke.HostKvElastic.__new__(ke.HostKvElastic)
    ex.counters = {}
    ex.fill_pool_bytes = 0
    ex._fill_pool_per = 0
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (free_mib * MIB, 32111 * MIB))
    return ex._fill_batch_fit(batch, torch.device("cuda", 0)), ke.fill_transient_estimate(1)


def test_the_fill_batch_leaves_verify_and_staging_free(monkeypatch):
    # formhp-latte-1029 FILL STAGE FREE: the staging's room is booked for the fill while a swap job stages (formb130 job 1468)
    monkeypatch.setattr(cf, "_swap_job_active", lambda: True)
    side = cf.handback_side_bytes() // MIB  # 136 + 256
    got, per = _fill_fit(monkeypatch, cf.NEAR_OOM_MIB + side + 40)
    assert got == max(1, (40 * MIB) // per)
    monkeypatch.setenv("FLLIPER_FORMHP_FILL_KEEP_SIDE", "0")
    got_old, _ = _fill_fit(monkeypatch, cf.NEAR_OOM_MIB + side + 40)
    assert got_old == 16 > got  # the near-OOM line alone let the fill take the decode's bookings


def test_the_fill_never_goes_below_one_expert(monkeypatch):
    got, _ = _fill_fit(monkeypatch, 100)
    assert got == 1  # soft: never a refusal


# ---------------------------------------------------------------------------------------------------------------------------
# 4. a staging unit converts what the room pays NOW
# ---------------------------------------------------------------------------------------------------------------------------
class _Tuner:
    def __init__(self, room_experts):
        self.room = room_experts

    def convert_batch(self, n):
        return types.SimpleNamespace(value=float(max(1, min(int(n), self.room))))


def _driver(room_experts):
    d = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
    d.settings = types.SimpleNamespace(lfu=True)
    d.executor = types.SimpleNamespace(tuner=_Tuner(room_experts))
    return d


def _job():
    return types.SimpleNamespace(path={})


def test_repro_formb130_job1468_a_unit_sized_at_the_job_start_splits_to_the_room_it_has_now():
    """Job 1468 was sized with the free VRAM before the 3382 MiB map-back (55-60 experts per conversion = the 152 MiB
    allocation); at the unit the room pays 1 expert (card free 360 MiB < SWAP_HARD_MIB + anything)."""
    d, job = _driver(room_experts=55), _job()
    seen = []

    def convert(run):
        seen.append(len(run))
        return len(run) * 10

    unit = d._unit_resized(job, convert)
    d.executor.tuner.room = 1  # the hand-back mapped the rows back, the decode took its cache
    run = [(0, k) for k in range(55)]
    assert unit(run) == 550
    assert seen == [1] * 55 and job.path["unit_resized"] == 1 and job.path["unit_resized_min"] == 1


def test_sub_runs_stay_consecutive_and_in_order():
    d, job = _driver(room_experts=4), _job()
    got = []
    unit = d._unit_resized(job, lambda r: got.append([it[1] for it in r]) or 0)
    unit([(0, k) for k in range(10, 20)])
    assert got == [[10, 11, 12, 13], [14, 15, 16, 17], [18, 19]]


def test_a_unit_the_room_pays_runs_whole():
    d, job = _driver(room_experts=64), _job()
    seen = []
    d._unit_resized(job, lambda r: seen.append(len(r)) or 0)([(0, k) for k in range(30)])
    assert seen == [30] and "unit_resized" not in job.path


def test_resize_off_is_the_job_start_batch(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_UNIT_RESIZE", "0")
    d, job = _driver(room_experts=1), _job()
    fn = lambda r: len(r)  # noqa: E731
    assert d._unit_resized(job, fn) is fn


# ---------------------------------------------------------------------------------------------------------------------------
# 5. the geometry comes from the scheduler
# ---------------------------------------------------------------------------------------------------------------------------
def test_scheduler_registers_the_geometry():
    from flliper.srt import formhp_scheduler_hooks as hooks

    cf.set_decode_verify_geometry(0, 0, 0)
    sched = types.SimpleNamespace(
        max_running_requests=6,
        server_args=types.SimpleNamespace(max_running_requests=6, speculative_algorithm="DFLASH",
                                          speculative_num_draft_tokens=8),
        model_config=types.SimpleNamespace(vocab_size=VOCAB))
    hooks.register_decode_verify_geometry(sched)
    assert cf.decode_verify_bytes() == PER_COPY * 3
    sched.server_args.speculative_algorithm = None  # no speculation: one sampled row per seat
    hooks.register_decode_verify_geometry(sched)
    assert cf.decode_verify_bytes() == SEATS * VOCAB * 4 * 3


# ---------------------------------------------------------------------------------------------------------------------------
# 6. the user reserve stands under every runtime line (formb130 boot, --rank-user-reserve-mib 640,0,0)
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def _reserve():
    old = dict(cf._USER_RESERVE)
    yield
    cf._USER_RESERVE.update(old)


def test_reserve_parse_of_the_host_rank():
    from flliper.srt import formhp_scheduler_hooks as hooks

    sa = types.SimpleNamespace
    assert hooks._host_user_reserve_mib(sa(rank_user_reserve_mib="640,0,0"), 0) == 640
    assert hooks._host_user_reserve_mib(sa(rank_user_reserve_mib="640,0,0"), 2) == 0
    assert hooks._host_user_reserve_mib(sa(rank_user_reserve_mib="896"), 0) == 896
    assert hooks._host_user_reserve_mib(sa(rank_user_reserve_mib="default"), 0) == 0
    assert hooks._host_user_reserve_mib(sa(rank_user_reserve_mib=None), 0) == 0
    assert hooks._host_user_reserve_mib(sa(rank_user_reserve_mib="x,y"), 0) == 0


def test_keep_holds_the_user_reserve(_reserve, monkeypatch):
    cf.set_user_reserve_mib(640)
    p = cf.handback_keep_parts(3010 * MIB)
    assert p["reserve"] == 640 * MIB and p["keep"] // MIB == 400 + 512 + 136 + 256 + 640
    assert cf.handback_fill_line_bytes() // MIB == 400 + 136 + 256 + 640  # the fill: all but the decode's cache
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_KEEP_RESERVE", "0")
    assert cf.handback_keep_parts(3010 * MIB)["reserve"] == 0  # A/B: a plan deduction only (formb130)


def test_repro_formb130b_the_reserve_card_keeps_the_reserve_after_the_hand_back(_reserve, monkeypatch):
    """3905 MiB lent, card free 4343 MiB after the empty_cache, reserve 640 -> "keeps 912", 441 MiB free one round
    later, staging_up OOM at 15 MiB. The reserve now stays free beside the decode, the verify and the staging."""
    cf.set_user_reserve_mib(640)
    card = SF._Card(free_mib=4343 - 3010, general_cache_mib=3010)
    ex = SF._elastic(card, transient_mib=3905)
    ex.handback_start = lambda why: None
    ex.handback_check = lambda now=None: None
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(cf, "room_linger_s", lambda: 0.0)
    monkeypatch.setattr(cf, "_host_general_cache", lambda: card.gc)
    monkeypatch.setattr(SC, "_corridor_floor_bytes", lambda: 1104 * MIB)
    monkeypatch.setitem(sys.modules, "torch", card.torch_stub())
    f = cf.ChunkFit(16384, 64)
    f._avail = card.free
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert _after_side_consumers(card) >= cf.NEAR_OOM_MIB + 640


def test_the_staging_soft_line_stands_above_the_reserve(_reserve, monkeypatch):
    from flliper.srt.planner import graph_pool_ledger as gpl

    monkeypatch.setattr(SC, "_corridor_floor_bytes", lambda: 1104 * MIB)
    monkeypatch.setattr(gpl, "last_private_free_or_none", lambda: None)
    dev = torch.device("cuda", 0)

    def room(free_mib):
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (free_mib * MIB, 32111 * MIB))
        return SC.staging_room_bytes(dev) // MIB

    assert room(600) == 88  # no reserve: min(256, 600 - 512)
    cf.set_user_reserve_mib(640)
    assert room(600) == 0  # below hard 512 + reserve 640
    assert room(1240) == 88  # min(256, 1240 - 512 - 640)
    assert room(1500) == 348  # the floor (1104) holds no reserve here: above max(floor, 512 + 640) = 348
    assert room(2000) == 848  # well above the line: free - (512 + 640)


# ---------------------------------------------------------------------------------------------------------------------------
# 7. a staging OOM drops the job and halves the room -- the cascade runs on
# ---------------------------------------------------------------------------------------------------------------------------
import threading  # noqa: E402


@pytest.fixture
def _oomdiv():
    SC._OOM_DIV[0], SC._OOM_OK_JOBS[0] = 1, 0
    yield
    SC._OOM_DIV[0], SC._OOM_OK_JOBS[0] = 1, 0


def _cascade(state):
    d = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
    d.state = state
    d.job = types.SimpleNamespace(id=36)
    d.disabled = None
    d.skips = {}
    d._done = threading.Event()
    d._done.set()
    d._up_done = threading.Event()
    d._up_done.set()
    d._tick_ev = threading.Event()
    d._bg_error = d._up_error = None
    d._cancel = False
    d._prerow = None
    return d


def _oom():
    return torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 118.00 MiB. GPU 0 ... 15.06 MiB is free.")


def test_repro_formb130b_a_staging_up_oom_no_longer_switches_the_cascade_off(_oomdiv, caplog):
    import logging

    d = _cascade(SC.CascadeSwapDriver.STAGING_UP)
    with caplog.at_level(logging.INFO, logger=SC.logger.name):
        d._disable(_oom())
    assert d.disabled is None and d.state == d.IDLE and d.job is None
    assert SC._OOM_DIV[0] == 2 and d.skips["oom_drop"] == 1
    assert "FORMHP-SWAP OOM job=36 dropped in staging_up" in caplog.text and "DISABLED" not in caplog.text
    d.state, d.job = d.STAGING_DOWN, types.SimpleNamespace(id=37)
    d._disable(_oom())
    assert d.disabled is None and SC._OOM_DIV[0] == 4
    room_share_div = SC._room_divisor()
    assert room_share_div == 4  # the staging room of the next jobs is a quarter


def test_the_back_off_eases_after_committed_jobs(_oomdiv, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_OOM_REGROW_JOBS", "4")
    SC._OOM_DIV[0] = 4
    for _ in range(3):
        SC.note_job_ok()
    assert SC._OOM_DIV[0] == 4
    SC.note_job_ok()
    assert SC._OOM_DIV[0] == 2
    for _ in range(4):
        SC.note_job_ok()
    assert SC._OOM_DIV[0] == 1
    SC.note_job_ok()
    assert SC._OOM_DIV[0] == 1


@pytest.mark.parametrize("state", ["prepared", "committing", "idle"])
def test_an_oom_outside_the_staging_keeps_the_disable(_oomdiv, state):
    d = _cascade(state)
    d._disable(_oom())
    assert d.disabled is not None and SC._OOM_DIV[0] == 1


def test_a_non_oom_error_keeps_the_disable(_oomdiv):
    d = _cascade(SC.CascadeSwapDriver.STAGING_DOWN)
    d._disable(RuntimeError("BAR1 UP slot 3 of seat 0 holds [1, 2, 3, 0]"))
    assert d.disabled is not None


def test_recover_off_keeps_the_disable(_oomdiv, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_OOM_RECOVER", "0")
    d = _cascade(SC.CascadeSwapDriver.STAGING_UP)
    d._disable(_oom())
    assert d.disabled is not None


def test_a_staging_worker_still_in_flight_keeps_the_disable(_oomdiv, monkeypatch):
    monkeypatch.setattr(SC, "_yield_wait_s", lambda: 0.01)
    d = _cascade(SC.CascadeSwapDriver.STAGING_DOWN)
    d._done.clear()
    d._disable(_oom())
    assert d.disabled is not None
