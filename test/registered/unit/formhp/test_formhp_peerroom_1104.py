# SPDX-License-Identifier: Apache-2.0
"""formhp-peerroom-1104 (package C, plan v7 rank 3): the partner cards' room in a prefill chunk -- priced at the physics, generic for N peers.

230bl (``..._e927864c93_1104_120613.D.log``): "peer1 binds 2688 rows (free 557 + trimmable 1009 - plan line = 542 MiB; measured price
62 + 0.1749 MiB/row)", 212 ``peer_cap`` refusals in ``next_refused_by``. The peer's line a + b x rows was fitted over agent-load rounds (p50 ~430 rows)
whose transient is dominated by the cold staging (raw l + Marlin l + raw l+1, 3 x 2.64 MiB per cold row of a window, at most the ring of 64 = 506 MiB);
that staging RISES with the chunk until ~2k rows and then saturates (PREFILLCLOCK 230bj+230bl: cold experts per layer p50 5.4 < 512 rows, 17.4 at
1-1.5k, 42.8-56 from 2k), and the row tensors stop at the 2048-row exchange sub-chunk. 230bj measured 555 MiB at 5511 rows; the line priced 1026.

The room price: a + ring_cap x staging + b x min(rows, knee); the peer sizes its ring (ST_CAP) to the room beside a full sub-chunk, so the staging
never narrows a chunk. Danger direction (mutants): a room priced too small -> near-OOM on the 3080.
"""

from __future__ import annotations

import os
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_peer_vram as pv  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture
def plan_first(monkeypatch):
    """formhp-a3width-1110 (b): these tests state the plan-FIRST arithmetic of formhp-peervram-1102 (a peer is planned to the plan line, the hard line only when the plan
    line gives < 1 page). Since (b) the plan line is soft at run time by default (FLLIPER_FORMHP_PEER_SOFT_PLAN, test_formhp_a3width_1110.py states that rule); the switch off
    is the bisect form these tests keep pinning."""
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_SOFT_PLAN", "0")

MIB = 1 << 20
#: Qwen3.8-Flash-Next config.json: hidden 2560, 48 layers, 512 experts, top-10, moe_intermediate 640; FORMHP-PLAN: 2.6367 MiB per expert-layer (NVFP4)
HIDDEN = 2560
EXPERT_MIB = 2.6367
BLOBS = 3                                                   # raw(l) + Marlin(l) + raw(l + 1): PC.PEER_RING_BLOBS_PER_ROW, counted independently here
SBLOB = BLOBS * EXPERT_MIB                                  # 7.91 MiB a ring row
PHYS = HIDDEN * 16 / MIB                                    # 0.0391 MiB a row: h bf16 + partial bf16 + fp32 cast + cold partial fp32 + sum fp32
KNEE = 2048
RING = 64
PLAN = 1024.0
HARD = 400.0


class Cuda:
    def __init__(self, free, reserved, allocated, total=20480):
        self.free, self.reserved, self.allocated, self.total = free * MIB, reserved * MIB, allocated * MIB, total * MIB
        self.peak = self.allocated

    def mem_get_info(self, *a, **k):
        return self.free, self.total

    def memory_allocated(self, *a, **k):
        return self.allocated

    def memory_reserved(self, *a, **k):
        return self.reserved

    def max_memory_allocated(self, *a, **k):
        return self.peak

    def max_memory_reserved(self, *a, **k):
        return self.reserved

    def reset_peak_memory_stats(self, *a, **k):
        self.peak = self.allocated

    def empty_cache(self):
        pass


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    fe.reset_for_tests()
    pv.detach_peer()
    pv.detach_host()
    pv.MEM["cuda"] = None
    pv._P.update(watch=None, samples=pv.deque(maxlen=pv.WINDOW_ROUNDS), minfree=None, near=0, trims=0, trim_mib=0, trim_ms=0.0, said_b=0.0, n=0,
                 last_free=None, last_ret=None, sub=0, sblob=0.0, phys=0.0, line=None, cap_said=None, cap_said_t=0.0, stage=0.0)
    cf.CACHE_TRIM.update(n=0, mib=0, t=-1e9, skipped_side=0)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 0)
    monkeypatch.setattr(pv, "model_price", lambda: (0.0, 0.0757))          # formhp_plan's seed at 2048 rows (155 MiB / 2048), as computed
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB", "1024")
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_VRAM_TRIM", "0")
    yield
    fe.reset_for_tests()
    pv.detach_peer()
    pv.detach_host()
    pv.MEM["cuda"] = None


def board(n_cards=3):
    return types.SimpleNamespace(stats=np.zeros((n_cards, PC.N_ST), dtype=np.float64))


def staging_mib(rows):
    """The measured rise of a peer's cold rows per window with the chunk (PREFILLCLOCK 230bj + 230bl, cold experts per layer p50, the window max ~1.5x
    the layer mean), capped at the ring."""
    pts = [(256, 5.4), (768, 11.4), (1280, 17.4), (1792, 34.0), (2304, 42.8), (2816, 44.8), (4352, 51.5), (6400, 56.2)]
    mean = pts[-1][1]
    for (r0, m0), (r1, m1) in zip(pts, pts[1:]):
        if rows <= r0:
            mean = m0
            break
        if rows <= r1:
            mean = m0 + (m1 - m0) * (rows - r0) / (r1 - r0)
            break
    return min(RING, int(round(1.5 * mean))) * SBLOB


def true_transient(rows, a=20.0):
    """What a peer round holds: its staging + the row tensors of ONE sub-chunk + a fixed part."""
    return staging_mib(rows) + PHYS * min(rows, KNEE) + a


def peer_rounds(rows_list, room=True, card=1, brd=None):
    """Drive the PEER side: attach, knee/staging/physics, prefill rounds whose allocator peak is ``true_transient``."""
    c = Cuda(free=1566, reserved=900, allocated=345)
    pv.MEM["cuda"] = c
    brd = brd if brd is not None else board()
    pv.attach_peer(brd, card, "cpu")
    pv.set_room_geometry(KNEE if room else None, SBLOB, HIDDEN)
    for rows in rows_list:
        pv.prefill_begin()
        c.peak = c.allocated + int(true_transient(rows) * MIB)
        pv.prefill_end(rows, stage_mib=staging_mib(rows))
    return brd, c


#: agent load (230bj prompt_rows p50 429 / p90 3947): mostly small rounds, a few wide ones
AGENT_ROWS = [128, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1152, 1344, 1600, 1856, 2304, 3072, 4096] * 3


def test_the_room_columns_are_appended_after_every_existing_column():
    assert PC.ST_PV_NEAR_T == 24 and [PC.ST_PV_SUB, PC.ST_PV_SBLOB, PC.ST_PV_RING, PC.ST_PV_PHYS] == [25, 26, 27, 28]
    assert [PC.ST_PV_STG_MEAS, PC.ST_PV_STG_BOUND] == [29, 30] and PC.ST_PV_POOL == 31 and PC.ST_PV_PUB_T == 32 and PC.ST_PV_UUID == 33 and PC.ST_PV_LENT_N == 34 and PC.N_ST == 35   # formhp-peerroom-fix-1104; formhp-vramboss-s4-1109: + ST_PV_POOL


# ----------------------------------------------------------------------------------------------------- the cause, against the physics
def test_root_cause_the_230bl_line_prices_the_staging_rise_as_a_per_row_cost():
    """The linear line over agent-load rounds measures b >> the row physics (the staging's rise); it under-prices a small round and over-prices a wide
    one. 230bj measured peaks: 3523 rows 502 MiB, 4213 520, 4864 528, 5511 555 -- all under ring x staging + physics x knee = 506 + 80 = 586."""
    pts = [(r, true_transient(r)) for r in AGENT_ROWS]
    a_old, b_old, _ = pv.fit_price(pts)
    assert b_old > 2.5 * PHYS, (a_old, b_old)                             # 230bl: 0.17 / 0.039 = 4.4x
    assert a_old + b_old * 5511 > 1.5 * 555                               # the line prices 5511 rows far above what 230bj measured
    for rows, mib in ((3523, 502), (4213, 520), (4864, 528), (5511, 555), (2356, 499), (1854, 471)):
        assert mib <= RING * SBLOB + PHYS * min(rows, KNEE) + 1.0, (rows, mib)
    assert RING * SBLOB == pytest.approx(506.2, abs=0.5) and PHYS == pytest.approx(0.0391, abs=1e-4)


def test_the_room_fit_measures_the_row_term_at_the_physics():
    brd, _c = peer_rounds(AGENT_ROWS)
    a, b = brd.stats[1, PC.ST_PV_A], brd.stats[1, PC.ST_PV_B]
    assert PHYS <= b <= 1.2 * PHYS and 0.0 <= a <= 40.0, (a, b)
    assert brd.stats[1, PC.ST_PV_SUB] == KNEE and brd.stats[1, PC.ST_PV_SBLOB] == pytest.approx(SBLOB) and brd.stats[1, PC.ST_PV_PHYS] == pytest.approx(PHYS)


def test_fit_room_rounds_at_the_knee_only_still_give_a_line_never_below_the_physics():
    got = pv.fit_room([(KNEE, 90.0 + i) for i in range(10)], PHYS)
    assert got is not None and got[1] == pytest.approx(PHYS) and got[0] == pytest.approx(90.0 + 9 - PHYS * KNEE, abs=1.5)
    assert pv.fit_room([(KNEE, 90.0)] * 3, PHYS) is None                   # below PREFILL_FIT_MIN_ROUNDS


# ----------------------------------------------------------------------------------------------------- 230bl replayed
def _host_view_of_peer(brd, card, free, ret, cap):
    brd.stats[card, PC.ST_PV_FREE], brd.stats[card, PC.ST_PV_RET] = free, ret
    brd.stats[card, PC.ST_CAP] = cap
    brd.stats[card, PC.ST_PV_RING] = RING
    brd.stats[card, PC.ST_PV_LASTMIN] = free


@pytest.mark.usefixtures("plan_first")
def test_230bl_12_14_17_the_peer_no_longer_binds_the_chunk_and_the_old_price_still_does(monkeypatch):
    brd, _c = peer_rounds(AGENT_ROWS)
    pv._P["last_free"], pv._P["last_ret"] = 557, 1009                       # the peer's round start: free 557 + trimmable 1009
    cap = pv.ring_cap(RING, brd)
    a, b = brd.stats[1, PC.ST_PV_A], brd.stats[1, PC.ST_PV_B]
    assert 1 <= cap < RING and a + cap * SBLOB + b * KNEE <= 557 + 1009 - PLAN, (cap, a, b)
    _host_view_of_peer(brd, 1, 557, 1009, cap)
    pv.attach_host(brd)
    rows, note, binding = pv.cap_rows(6144, 64)
    assert (rows, binding) == (6144, None), note
    # the same card priced by the 230bl line (62 + 0.1749 MiB/row, linear): 2688 rows, as logged
    brd.stats[1, PC.ST_PV_A], brd.stats[1, PC.ST_PV_B], brd.stats[1, PC.ST_PV_AMAX] = 62.0, 0.1749, 62.0
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ROOM", "0")
    rows0, note0, binding0 = pv.cap_rows(6144, 64)
    assert (rows0, binding0) == (2688, "peer1") and "peer1 binds 2688 rows" in note0


def test_the_binding_list_of_230bl_is_cleared_every_logged_peer_state_carries_any_width():
    """The 212 binds of 230bl came from budgets 538-553 MiB (free + trimmable - plan line, 30 distinct states read from the log). Under the room price
    every one of them carries a 16384-row chunk -- the -90 % acceptance in the replay (the peer state, the measured row line)."""
    states = [(1257, 312), (1071, 500), (1257, 310), (1129, 442), (1071, 499), (1143, 428), (1437, 140), (1145, 430), (1095, 477), (1525, 37),
              (585, 977), (999, 570), (957, 616), (1533, 41), (1351, 223), (557, 1009)]
    brd, _c = peer_rounds(AGENT_ROWS)
    pv.attach_host(brd)
    bound = 0
    for free, ret in states:
        pv._P["last_free"], pv._P["last_ret"], pv._P["cap_said"] = free, ret, None
        cap = pv.ring_cap(RING, brd)
        _host_view_of_peer(brd, 1, free, ret, cap)
        rows, _note, binding = pv.cap_rows(16384, 64)
        bound += binding is not None
        assert cap >= 40, (free, ret, cap)                                   # the price: at most ~24 of 64 cold rows a window go to the host card
    assert bound == 0


# ----------------------------------------------------------------------------------------------------- danger direction: room too big -> near-OOM
def _peak_free(free, ret, a, cap, rows):
    """The peer card's free bytes at the peak of a round of ``rows`` rows run with ring ``cap``: the TRUE staging (3 blobs, counted here, not by the
    module), the row tensors of one sub-chunk at the physics, the fixed part."""
    return free + ret - (a + cap * BLOBS * EXPERT_MIB + PHYS * min(rows, KNEE))


@pytest.mark.parametrize("free,ret", [(557, 1009), (1100, 0), (700, 300), (1300, 600), (2400, 0), (450, 200), (1050, 60)])
def test_danger_the_room_never_plans_a_peer_round_below_the_plan_line_and_never_near_oom(free, ret):
    """MUTANT TARGET (Peer-Room zu gross -> near-OOM auf der 3080). For every peer state: the ring the peer publishes and the width the host gives
    must leave the card's peak free at or above the plan line wherever the host does not bind (and above the hard line always, where one ring row
    and the knee fit at all)."""
    brd, _c = peer_rounds(AGENT_ROWS)
    a, b = brd.stats[1, PC.ST_PV_A], brd.stats[1, PC.ST_PV_B]
    pv._P["last_free"], pv._P["last_ret"], pv._P["cap_said"] = free, ret, None
    cap = pv.ring_cap(RING, brd)
    assert 1 <= cap <= RING                                                  # ST_CAP <= 0 would read as 'unpublished' = START_PEER_CAP (32) on the host
    _host_view_of_peer(brd, 1, free, ret, cap)
    pv.attach_host(brd)
    for want in (512, 2048, 6144, 16384, 65536):
        rows, _note, binding = pv.cap_rows(want, 64)
        peak = _peak_free(free, ret, 20.0, cap, rows)                       # the test world's TRUE fixed part (true_transient), not the module's fit
        plan_fits = free + ret - PLAN >= a + cap * SBLOB + b * min(want, KNEE)
        if binding is None and plan_fits:
            assert peak >= PLAN - 1.0, (free, ret, cap, want, rows, peak)
        elif binding is not None and "HARD" not in _note:
            assert peak >= PLAN - 1.0 - b * 64, (free, ret, cap, want, rows, peak, _note)   # a cut width: page aligned under the plan line
        # the plan line yields nothing: the HARD line (400) is the named soft fallback of 1102 -- the floor holds everywhere a ring row fits above it
        if free + ret - HARD >= a + SBLOB + b * 64:
            assert peak >= HARD - 1.0, (free, ret, cap, want, rows, peak, _note)
    # nemochonk-422b-1225: a full ring leaves the air above the hard line, whatever the 5090 plans to
    if free + ret - HARD - pv.RING_AIR_MIB >= a + SBLOB + b * KNEE:
        assert _peak_free(free, ret, a, cap, 65536) >= HARD + pv.RING_AIR_MIB - 1.0, (free, ret, cap)
    # where one ring row and the knee fit above the plan line, the peer never binds
    if free + ret - PLAN >= a + SBLOB + b * KNEE:
        assert pv.cap_rows(65536, 64)[2] is None


def test_the_ring_published_is_at_least_one_and_the_host_table_reads_it_as_published():
    brd, _c = peer_rounds(AGENT_ROWS)
    pv._P["last_free"], pv._P["last_ret"] = 300, 0                          # under the plan line: nothing fits
    cap = pv.ring_cap(RING, brd)
    assert cap == 1
    brd.stats[1, PC.ST_CAP] = cap
    rm = PC.RateModel(types.SimpleNamespace(stats=brd.stats))
    assert rm.table()[1, PC.ST_CAP] == 1                                     # not the START_PEER_CAP seed (32) of an unpublished ring


def test_ring_cap_leaves_the_ring_alone_off_switch_foreign_board_no_reading_or_no_knee(monkeypatch):
    brd, _c = peer_rounds(AGENT_ROWS)
    pv._P["last_free"], pv._P["last_ret"] = 300, 600
    assert pv.ring_cap(RING, board()) == RING                                # another board than the attached one
    assert pv.ring_cap(RING, brd) < RING
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ROOM", "0")
    assert pv.ring_cap(RING, brd) == RING
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_ROOM")
    pv._P["last_free"] = None
    assert pv.ring_cap(RING, brd) == RING                                    # no free bytes read yet
    pv._P["last_free"], pv._P["last_ret"] = 50000, 0
    assert pv.ring_cap(RING, brd) == RING                                    # never above the ring (the fit only narrows)


def test_switch_off_keeps_the_linear_samples_and_publishes_no_knee(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ROOM", "0")
    brd, _c = peer_rounds(AGENT_ROWS)
    assert brd.stats[1, PC.ST_PV_SUB] == 0 and brd.stats[1, PC.ST_PV_B] > 2.5 * PHYS
    assert max(r for r, _m in pv._P["samples"]) == 4096                       # rows not clipped at the knee


# ----------------------------------------------------------------------------------------------------- generic N peers
@pytest.mark.usefixtures("plan_first")
def test_a_third_and_fourth_peer_are_priced_and_can_bind():
    brd = board(n_cards=5)                                                    # host + 4 partner cards (2x 3080 + 2x V100)
    for c in (1, 2, 3, 4):
        brd.stats[c, PC.ST_PV_SUB], brd.stats[c, PC.ST_PV_SBLOB], brd.stats[c, PC.ST_PV_PHYS] = KNEE, SBLOB, PHYS
        brd.stats[c, PC.ST_PV_A], brd.stats[c, PC.ST_PV_B], brd.stats[c, PC.ST_PV_AMAX], brd.stats[c, PC.ST_PV_ROUNDS] = 20.0, PHYS, 20.0, 12
        _host_view_of_peer(brd, c, 2400, 0, RING)
    _host_view_of_peer(brd, 4, 20 + RING * SBLOB + 0.75 * PHYS * KNEE + 1, 0, RING)     # card 4: the rows of half a sub-chunk leave half of what they take free, more would not
    pv.attach_host(brd)
    rows, note, binding = pv.cap_rows(8192, 64)
    assert binding == "peer4" and rows == KNEE // 2 and "peer4 binds" in note and "room: staging" in note, note
    assert pv.peer_cards() == [1, 2, 3, 4]


def test_the_peer_vram_fit_effect_line_survives_a_third_peer():
    import flliper.srt.feature_effect_lines as fel

    brd = board(n_cards=4)
    for c in (1, 2, 3):
        _host_view_of_peer(brd, c, 2400, 0, RING)
        brd.stats[c, PC.ST_PV_A], brd.stats[c, PC.ST_PV_B], brd.stats[c, PC.ST_PV_ROUNDS] = 20.0, 0.5, 12
    brd.stats[3, PC.ST_PV_FREE] = 1500
    pv.attach_host(brd)
    pv.cap_rows(8192, 64)
    now = time.monotonic()
    fe._STATE["t0"] = now
    lines = [ln for ln in fe.tick(now + 61) if " name=peer-vram-fit " in ln]
    assert lines and "bind_peer3=1" in lines[0] and "a_p50_peer3=20" in lines[0], lines
    assert fel._PV_LAST["near"][3] == 0.0


# ----------------------------------------------------------------------------------------------------- FEATURE-EFFECT peer-room + wiring
def _kv(line):
    return dict(t.partition("=")[::2] for t in line.split()[1:])


def test_effect_peer_room_metric_physics_binds_and_near_oom():
    brd, _c = peer_rounds(AGENT_ROWS)
    pv._P["last_free"], pv._P["last_ret"] = 557, 1009
    cap = pv.ring_cap(RING, brd)
    _host_view_of_peer(brd, 1, 557, 1009, cap)
    pv.attach_host(brd)
    for _ in range(3):
        pv.cap_rows(6144, 64)
    now = time.monotonic()
    fe._STATE["t0"] = now
    kv = _kv([ln for ln in fe.tick(now + 61) if " name=peer-room " in ln][0])
    assert kv["verdict"] == "OK" and kv["metric"] == "peer_mib_per_row" and kv["decisions"] == "3" and kv["peer_cap"] == "0"
    assert float(kv["physics"]) == pytest.approx(PHYS, abs=1e-3) and float(kv["cap_p50_peer1"]) == cap and kv["rueckhol_ms"] == "0"
    fe.reset_for_tests()
    pv.cap_rows(6144, 64)
    brd.stats[1, PC.ST_PV_NEAR] = 2
    pv.cap_rows(6144, 64)
    now = time.monotonic()
    fe._STATE["t0"] = now
    kv = _kv([ln for ln in fe.tick(now + 61) if " name=peer-room " in ln][0])
    assert kv["verdict"] == "HARM" and kv["near_oom_delta"] == "2"


def test_the_executor_publishes_the_room_ring_and_stashes_the_staging_before_update_ring():
    import inspect

    blob = int(EXPERT_MIB * MIB)
    sh = PC.create_local({"layers": 2, "rows": 128, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": blob})
    ex = PC.PeerColdExecutor(sh, 0, device="cpu", wave=RING, stager=lambda layer, rows: (None, len(rows), 0), ring_max=RING, sub_rows=KNEE,
                             hidden=HIDDEN)
    ex.mem_fn = lambda: int(400 * MIB)
    assert sh.stats[ex.card, PC.ST_PV_SUB] == KNEE and sh.stats[ex.card, PC.ST_PV_SBLOB] == pytest.approx(BLOBS * blob / MIB)
    ex.stage_copy(0, list(range(40)))
    ex.end_round(2)
    assert ex.clock.stage_mib == pytest.approx(40 * BLOBS * blob / MIB)
    pv._P["last_free"], pv._P["last_ret"] = 300, 600
    ex._publish_ring("test")
    assert 1 <= sh.stats[ex.card, PC.ST_CAP] < RING and sh.stats[ex.card, PC.ST_PV_RING] == RING
    src_end = inspect.getsource(PC.PeerColdExecutor.end_round)
    assert src_end.index("self.clock.stage_mib =") < src_end.index("self.update_ring()")
    assert "stage_mib=float(getattr(self, \"stage_mib\", 0.0))" in inspect.getsource(PC.PeerPrefillClock.end)
    assert "self.publish_room()" in inspect.getsource(PC.PeerColdExecutor.idle_tick) and "row[ST_CAP] = float(self._room_cap())" in inspect.getsource(PC.PeerColdExecutor.publish_room)
    from flliper.srt import formhp_construct as fc

    assert "sub_rows=int(_geo.prefill_sub_chunk_rows)" in inspect.getsource(fc)


def test_every_literal_log_format_of_the_module_has_as_many_placeholders_as_arguments():
    import importlib.util

    spec = importlib.util.spec_from_file_location("_pv1102", os.path.join(os.path.dirname(__file__), "test_formhp_peervram_1102.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                                             # the same counter as the 1102 suite
    assert mod._logger_format_defects(pv.__file__) == []


def test_the_room_lines_format_with_real_arguments(caplog):
    import logging

    with caplog.at_level(logging.INFO, logger=pv.logger.name):
        brd, _c = peer_rounds(AGENT_ROWS)
        pv._P["last_free"], pv._P["last_ret"] = 557, 1009
        pv.ring_cap(RING, brd)
        _host_view_of_peer(brd, 1, 557, 1009, 50)
        pv.attach_host(brd)
        pv.cap_rows(6144, 64)
    msgs = [r.getMessage() for r in caplog.records if "PEERROOM" in r.msg or "price line" in r.msg]
    assert any("PEERROOM on card=1" in m for m in msgs) and any("PEERROOM card=1 ring=64 cap=" in m for m in msgs)
    assert any("PEERROOM on (host)" in m for m in msgs) and any("room=on" in m for m in msgs), msgs


# ----------------------------------------------------------------------------------------------------- formhp-peerroom-fix-1104 (review pc-review-1104)
def test_u5_an_unpublished_ring_is_priced_as_the_split_takes_it_not_as_one_row():
    """Review U5: the split reads ST_CAP <= 0 as START_PEER_CAP (32 rows, ``RateModel.table``); the price must read it the same -- one row x 7.9 MiB
    against 32 x 7.9 = 253 MiB of staging the split would hand the card. MUTANT TARGET: ``stage = max(1, cap) x sblob`` must be red here."""
    brd = board()
    brd.stats[1, PC.ST_PV_SUB], brd.stats[1, PC.ST_PV_SBLOB], brd.stats[1, PC.ST_PV_PHYS] = KNEE, SBLOB, PHYS
    # a q0.9 intercept of 20 MiB and a worst round of 700 (the intercept below the plan line): free 1040 carries ONE ring row beside a full sub-chunk (700 + 8 + 80), with 32 rows (700 + 253) not even
    # its rows and half of what they take
    brd.stats[1, PC.ST_PV_A], brd.stats[1, PC.ST_PV_B], brd.stats[1, PC.ST_PV_AMAX], brd.stats[1, PC.ST_PV_ROUNDS] = 20.0, PHYS, 700.0, 12
    free = 1040.0
    _host_view_of_peer(brd, 1, free, 0, 0)
    assert PC.RateModel(types.SimpleNamespace(stats=brd.stats)).table()[1, PC.ST_CAP] == PC.START_PEER_CAP
    pv.attach_host(brd)
    rows, note, binding = pv.cap_rows(16384, 64)
    assert binding == "peer1" and rows < KNEE and f"staging {PC.START_PEER_CAP * SBLOB:.0f} MiB" in note, note
    brd.stats[1, PC.ST_CAP] = 1
    assert pv.cap_rows(16384, 64)[2] is None                                 # published as one row: the card carries every width


def test_the_measured_staging_is_published_beside_its_bound_and_an_overrun_is_an_impl_gap():
    brd, c = peer_rounds(AGENT_ROWS[:3])
    pv.prefill_begin()
    c.peak = c.allocated + 400 * MIB
    pv.prefill_end(2048, stage_mib=380.0, stage_meas_mib=372.5)
    assert brd.stats[1, PC.ST_PV_STG_MEAS] == pytest.approx(372.5) and brd.stats[1, PC.ST_PV_STG_BOUND] == pytest.approx(380.0)
    pv._P["last_free"], pv._P["last_ret"] = 557, 1009
    _host_view_of_peer(brd, 1, 557, 1009, pv.ring_cap(RING, brd))
    pv.attach_host(brd)
    pv.cap_rows(6144, 64)
    now = time.monotonic()
    fe._STATE["t0"] = now
    kv = _kv([ln for ln in fe.tick(now + 61) if " name=peer-room " in ln][0])
    assert kv["staging_meas_over_bound"] == "0" and float(kv["staging_meas_mib_max"]) == pytest.approx(372.5, abs=0.1) and kv["verdict"] != "IMPL_GAP"
    fe.reset_for_tests()
    pv.prefill_begin()
    pv.prefill_end(2048, stage_mib=380.0, stage_meas_mib=455.0)             # converter buffers grew with n: the bound under-books
    pv.cap_rows(6144, 64)
    now = time.monotonic()
    fe._STATE["t0"] = now
    kv = _kv([ln for ln in fe.tick(now + 61) if " name=peer-room " in ln][0])
    assert kv["verdict"] == "IMPL_GAP" and kv["staging_meas_over_bound"] == "1" and "exceeded its computed bound" in kv["why"].replace("_", " ")


def test_the_executor_hands_the_rounds_measured_staging_to_the_clock_and_starts_the_next_round_clean():
    import inspect

    sh = PC.create_local({"layers": 2, "rows": 128, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": int(EXPERT_MIB * MIB)})
    ex = PC.PeerColdExecutor(sh, 0, device="cpu", wave=RING, stager=lambda layer, rows: (None, len(rows), 0), ring_max=RING, sub_rows=KNEE,
                             hidden=HIDDEN)
    ex.mem_fn = lambda: int(400 * MIB)
    ex.end_round(2)
    assert ex.clock.stage_meas_mib == -1.0                                   # no CUDA staging: not measured, nothing published
    ex.cuda, ex._stg_round, ex._stg_raw[1] = True, int(300 * MIB), 5
    try:
        ex.end_round(2)
    finally:
        ex.cuda = False
    assert ex.clock.stage_meas_mib == pytest.approx(300.0) and ex._stg_round == 0 and ex._stg_raw == {}
    src = inspect.getsource(PC.PeerColdExecutor)
    assert "_alloc_bytes(self.device) - a_pre" in src and "_pw.open_watch(torch.cuda)" in src and "self._stg_win + int(self._stg_raw.get(nl, 0))" in src
    assert "stage_meas_mib=float(getattr(self, \"stage_meas_mib\", -1.0))" in inspect.getsource(PC.PeerPrefillClock.end)


def test_the_cuda_stage_path_keeps_the_converters_own_layer_switch():
    """Review npeer-pcfix-1104 P1: the staging measurement must not decide which converter gets ``layer=`` -- NVFP4
    (``ggml_gate_up_to_marlin_gpu(..., block=None)``) and INT4 take NO ``layer`` (TypeError on every 3080 cold window), GGUF (``wants_layer``)
    needs it. The CUDA branch of ``stage_finish`` runs here with CUDA-less stand-ins (``self.cuda`` forced on; the allocator reads fail and are
    swallowed as the instrument does)."""
    import torch

    sh = PC.create_local({"layers": 2, "rows": 128, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": 64})
    ex = PC.PeerColdExecutor(sh, 0, device="cpu", wave=8, stager=lambda layer, rows: (None, len(rows), 0))
    seen = []

    def plain(w13b, w2b, sg, sd):                                                 # NVFP4 / INT4: no layer parameter
        seen.append(("plain", None))
        return "mb"

    def gguf(w13b, w2b, sg, sd, layer=None):
        seen.append(("gguf", layer))
        return "mb"

    gguf.wants_layer = True
    w13b, w2b = torch.zeros((2, 4), dtype=torch.uint8), torch.zeros((2, 4), dtype=torch.uint8)
    ex.cuda = True
    try:
        for conv in (plain, gguf):
            ex._stream = types.SimpleNamespace(convert=conv, _copy_stream=None)
            st = ex.stage_finish(("cuda", 7, [1, 2], w13b, w2b, None, [1.0, 1.0], [1.0, 1.0], None))
            assert st is not None and st.mb == "mb"
    finally:
        ex.cuda = False
    assert seen == [("plain", None), ("gguf", 7)]


def test_the_board_with_the_staging_columns_is_a_new_version_and_carries_its_stats_width():
    """Review npeer-pcfix-1104 (named): N_ST 29 -> 31 moves every stats-following board offset -- VERSION 3 and header[5] = N_ST."""
    sh = PC.create_local({"layers": 2, "rows": 8, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": 64})
    sh.publish({})
    assert (int(sh.header[1]), int(sh.header[5])) == (PC.VERSION, PC.N_ST) == (7, 35)   # s4d N1: + ST_PV_PUB_T, VERSION 6; formhp-vramboss-s4-1109: N_ST 31 -> 32 (ST_PV_POOL), VERSION 3 -> 5
