# SPDX-License-Identifier: Apache-2.0
"""formhp-peernearoom-1103 (part 3): a peer's near-OOM death steps THAT card's OOM reserve (the rule 24.10. OOM strategy) -- 230be: both peers NEAR-OOM
 (free at the peak 269 / 161 MiB), PEER-DEAD "heartbeat silent for 5.3 s", the ledger kept step 0 (only the torch OOM observer wrote a
step). Review peervram-review-1103 M1 (death reason), M2 (the peer's own NEAR-OOM time stamp, window <= 15 s), M3 (the death boot is an OOM boot), M4 (no
2-peer literals: card = 1 + seat). The reviewer's two probes are kept here as regression tests (they were green on the gap). CPU only."""

from __future__ import annotations

import inspect
import json
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_peer_vram as pv  # noqa: E402
from flliper.srt import formhp_vram_ledger as fvl  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture
def host(monkeypatch):
    pv.detach_peer()
    pv.detach_host()
    b = types.SimpleNamespace(stats=np.zeros((4, PC.N_ST), dtype=np.float64))     # 3 peer rows: nothing here assumes two peers
    pv.attach_host(b)
    calls = []
    monkeypatch.setattr(fvl, "near_oom_death", lambda card, free, why: calls.append((card, free)) or "line")
    yield b, calls
    pv.detach_host()
    pv.detach_peer()


def near(b, card, t, lastmin=161.0, n=1.0):
    b.stats[card, PC.ST_PV_FREE] = 1633.0
    b.stats[card, PC.ST_PV_NEAR], b.stats[card, PC.ST_PV_LASTMIN], b.stats[card, PC.ST_PV_NEAR_T] = n, lastmin, t


def test_230be_heartbeat_silent_5s_after_the_near_oom_steps_that_card(host):
    b, calls = host
    near(b, 2, t=1000.0)
    assert pv.on_peer_dead(2, "heartbeat silent for 5.3 s (> 5.0 s)", now=1005.3) == "line"
    assert pv.on_peer_dead(1, "heartbeat silent for 5.3 s (> 5.0 s)", now=1005.3) is None      # card 1 stamped no NEAR-OOM
    assert pv.on_peer_dead(2, "heartbeat silent for 9.0 s (> 5.0 s)", now=1006.0) is None      # once per card and boot
    assert calls == [(2, 161.0)]


def test_reviewer_probe_unseen_old_near_oom_is_not_fresh(host):
    """Review probe (green on the gap): a NEAR-OOM 900 s old that the host never looked at + an unrelated death stepped the card."""
    b, calls = host
    near(b, 1, t=101.0, lastmin=300.0)
    assert pv.on_peer_dead(1, "heartbeat silent for 5.3 s (> 5.0 s)", now=101.0 + 900.0) is None and calls == []


def test_reviewer_probe_shutdown_within_the_window_does_not_count(host):
    b, calls = host
    near(b, 2, t=100.0, lastmin=390.0, n=2.0)
    assert pv.on_peer_dead(2, "state=exited (host requested shutdown)", now=110.0) is None and calls == []


@pytest.mark.parametrize("why,shutdown,counts", [
    ("heartbeat silent for 5.3 s (> 5.0 s)", False, True),
    ("pid 792 is gone (killed/OOM/crashed without a board record)", False, True),
    ("pid 792 is gone (killed/OOM/crashed without a board record)", True, False),     # the teardown
    ("heartbeat silent for 5.3 s (> 5.0 s)", True, False),                             # the host is shutting down
    ("state=exited (host requested shutdown)", False, False),
    ("state=error (FormhpTierMapDivergence: tier map differs at layer 3)", False, False),
    ("state=error (OutOfMemoryError: CUDA out of memory. Tried to allocate 100.00 MiB)", False, True),
])
def test_review_m1_only_a_hang_a_kill_or_an_oom_error_counts(host, why, shutdown, counts):
    b, calls = host
    near(b, 3, t=50.0)
    got = pv.on_peer_dead(3, why, shutdown=shutdown, now=55.0)
    assert (got == "line") is counts and (calls == [(3, 161.0)]) is counts


def test_review_m2_the_window_is_15s_from_the_peers_own_stamp(host):
    b, calls = host
    near(b, 1, t=200.0)
    assert pv.on_peer_dead(1, "heartbeat silent for 5.3 s", now=216.0) is None             # 16 s > 15 s
    near(b, 2, t=200.0)
    assert pv.on_peer_dead(2, "heartbeat silent for 5.3 s", now=214.9) == "line"
    assert pv.NEAR_DEATH_WINDOW_S <= 15.0


def test_review_m2_the_peer_stamps_its_near_oom_at_once(monkeypatch):
    pv.detach_peer()
    b = types.SimpleNamespace(stats=np.zeros((3, PC.N_ST), dtype=np.float64))
    pv.attach_peer(b, 2, "cpu")
    monkeypatch.setattr(pv.time, "monotonic", lambda: 4242.0)
    pv.note_ledger(2, 161.0)
    assert b.stats[2, PC.ST_PV_NEAR] == 1 and b.stats[2, PC.ST_PV_LASTMIN] == 161.0 and b.stats[2, PC.ST_PV_NEAR_T] == 4242.0
    pv.note_ledger(2, 900.0)                                                                # no NEAR-OOM: the stamp stays
    assert b.stats[2, PC.ST_PV_NEAR_T] == 4242.0
    pv.detach_peer()


# ------------------------------------------------------------------------------------------------ the store (M3)
@pytest.fixture
def host_ledger(tmp_path, monkeypatch):
    path = str(tmp_path / "store.json")
    lines = []
    led = types.SimpleNamespace(key="formX", path=path, totals_mib=None, boot="230be",
                                _emit=lambda line, level=None: lines.append(line) or line)
    monkeypatch.setitem(fvl._CARD, "ledger", led)
    return led, path, lines


def _ent(path, card):
    return fvl.card_entry("formX", card, path, json.load(open(path)))


def test_near_oom_death_raises_one_small_step_for_that_card_only(host_ledger):
    led, path, lines = host_ledger
    fvl.near_oom_death(2, 161.0, "peer card 2 died")
    assert fvl.stored_oom_step(_ent(path, 2))[0] == 256 and fvl.stored_oom_step(_ent(path, 1))[0] == 0
    fvl.near_oom_death(2, 161.0, "again")
    assert fvl.stored_oom_step(_ent(path, 2))[0] == 256 and "already raised" in lines[-1]
    fvl.near_oom_death(1, 351.0, "peer card 1 died")
    assert fvl.stored_oom_step(_ent(path, 1))[0] == 128 and "OOM-RESERVE card=1 0 -> 128 MiB" in lines[-1]


def test_review_m3_the_death_boot_is_an_oom_boot_and_the_next_plan_does_not_lower(host_ledger):
    led, path, lines = host_ledger
    # the peer's last record (30 s before the death) looked healthy: loaded, margin above the step
    fvl.update_card("formX", 2, lambda ent: ent.setdefault("boots", []).append(
        {"boot": "230be", "oom": False, "serve_s": 1600.0, "busy_s": 1500.0, "min_margin_mib": 600.0}), path)
    fvl.near_oom_death(2, 161.0, "peer card 2 died")
    ent = _ent(path, 2)
    rec = [b for b in ent["boots"] if b["boot"] == "230be"][0]
    assert rec["oom"] is True and rec["near_oom_death"] is True and not fvl.healthy_boot(rec)
    step, why = fvl.oom_step_for_plan(ent, boot="next", card=2)
    assert step == 256, why                                                                # not lowered by the death boot
    # the card's own late record write keeps the mark
    late = {"boot": "230be", "oom": False, "serve_s": 1610.0, "busy_s": 1500.0, "min_margin_mib": 600.0}
    merged = fvl.merge_boot_record(ent, late)
    assert merged["oom"] is True and merged["near_oom_death"] is True


def test_review_m3_a_peer_without_any_record_gets_one(host_ledger):
    led, path, lines = host_ledger
    fvl.near_oom_death(1, 300.0, "peer card 1 died")
    rec = [b for b in _ent(path, 1)["boots"] if b["boot"] == "230be"][0]
    assert rec["oom"] is True and rec["near_oom_death"] is True


def test_near_oom_death_switch_names_only(host_ledger, monkeypatch):
    led, path, lines = host_ledger
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_NEAR_DEATH_STEP", "0")
    fvl.near_oom_death(2, 161.0, "peer card 2 died")
    assert not os.path.exists(path) and "NOT raised" in lines[-1]


# ------------------------------------------------------------------------------------------------ M4: no 2-peer literals
def test_review_m4_the_card_is_1_plus_seat_for_n_peers(monkeypatch):
    from flliper.srt import formhp_detach as D

    got = []
    monkeypatch.setattr(pv, "on_peer_dead", lambda card, why, shutdown=False, now=None: got.append((card, shutdown)))
    monkeypatch.setattr(D, "PID_GONE_DEFER_S", 0.01)
    monkeypatch.setitem(D._HOST_STOP, "on", False)
    board = types.SimpleNamespace(shutdown_requested=lambda: False)
    D._peer_dead_ledger(board, {7: 3, 5: 1, 6: 2}, 7, "heartbeat silent for 5.3 s").join(5)
    assert got == [(3, False)]
    geo = types.SimpleNamespace(seat_of=lambda r: {5: 0, 6: 1, 7: 2}[r])
    assert D._peer_cards_of(types.SimpleNamespace(geometry=geo), (5, 6, 7)) == {5: 1, 6: 2, 7: 3}
    board_down = types.SimpleNamespace(shutdown_requested=lambda: True)
    D._peer_dead_ledger(board_down, {7: 3}, 7, "pid 9 is gone").join(5)
    assert got[-1] == (3, True)


def test_review_m4_no_literal_peer_cards_and_the_ledger_role_is_generic():
    src = inspect.getsource(pv.on_peer_dead) + inspect.getsource(pv.death_counts)
    assert "(1, 2)" not in src and "int(rank)" not in src
    assert [fvl.card_of_role(r, 9) for r in ("host", "peer", "peer1", "peer2", "peer3", "other")] == [0, 1, 1, 2, 3, 9]


def test_the_host_monitor_is_wired_with_the_card_map():
    from flliper.srt import formhp_detach as D

    src = inspect.getsource(D)
    # formhp-v100-1106: the card map covers the external partners too (all_peers = the TP peers + the board's external ranks)
    assert "on_failure=lambda r, why: _peer_dead_ledger(board, peer_cards, r, why)" in src and "_peer_cards_of(ex, all_peers)" in src


def test_the_switch_is_registered_default_on():
    from flliper.srt.environ import envs

    assert bool(envs.FLLIPER_FORMHP_VRAMLEDGER_NEAR_DEATH_STEP.get()) is True


# ------------------------------------------------------------------------------------------------ v2: the ordinary SIGTERM stop (review B-M1, 04.11.)
class _Board:
    def __init__(self):
        self.down = False

    def shutdown_requested(self):
        return self.down                     # SIGTERM reached the peers; host_exit (scheduler.py finally) has not run yet


@pytest.fixture
def sigterm(host, monkeypatch):
    from flliper.srt import formhp_detach as D

    b, calls = host
    monkeypatch.setattr(D, "PID_GONE_DEFER_S", 0.3)
    monkeypatch.setitem(D._HOST_STOP, "on", False)
    return D, b, calls


def test_reviewer_probe2_an_ordinary_sigterm_stop_raises_no_step(sigterm):
    """Review probe 2 (green on the gap): NEAR-OOM 8 s before ``docker stop``, the peer pid vanishes before host_exit -- stepped card 1. Now the
    pid-gone classification waits PID_GONE_DEFER_S, meanwhile the host's SIGTERM pre-drain sets the stop flag."""
    import time as _t

    D, b, calls = sigterm
    near(b, 1, t=_t.monotonic() - 8.0, lastmin=380.0)
    th = D._peer_dead_ledger(_Board(), {1: 1, 2: 2}, 1, "pid 706 is gone (killed/OOM/crashed without a board record)")
    D._note_host_stopping(0.0)                # the host's SIGTERM handler (S104 pre-drain) runs within the deferral
    th.join(5)
    assert calls == [], calls


def test_the_board_shutdown_seen_after_the_deferral_also_holds(sigterm):
    import time as _t

    D, b, calls = sigterm
    near(b, 1, t=_t.monotonic() - 8.0)
    bd = _Board()
    th = D._peer_dead_ledger(bd, {1: 1}, 1, "pid 706 is gone (killed/OOM/crashed without a board record)")
    bd.down = True                            # host_exit came within the deferral
    th.join(5)
    assert calls == []


def test_a_real_kill_without_any_stop_still_counts_after_the_deferral(sigterm):
    import time as _t

    D, b, calls = sigterm
    t0 = _t.monotonic()
    near(b, 2, t=t0 - 14.0)                   # 14 s before the death: inside the window even though classified 0.3 s later
    th = D._peer_dead_ledger(_Board(), {1: 1, 2: 2}, 2, "pid 793 is gone (killed/OOM/crashed without a board record)")
    th.join(5)
    assert calls == [(2, 161.0)] and _t.monotonic() - t0 >= 0.3


def test_the_classification_runs_off_the_monitor_lock_and_the_caller_thread(sigterm, monkeypatch):
    import threading as _th

    D, b, calls = sigterm
    seen = {}
    monkeypatch.setattr(pv, "on_peer_dead", lambda card, why, shutdown=False, now=None: seen.setdefault("thread", _th.current_thread().name))
    D._peer_dead_ledger(_Board(), {1: 1}, 1, "heartbeat silent for 5.3 s (> 5.0 s)").join(5)
    assert seen["thread"].startswith("formhp-peer-death-") and seen["thread"] != _th.current_thread().name


def test_the_stop_flag_rides_the_s104_sigterm_pre_drain(monkeypatch):
    from flliper.srt import formhp_detach as D
    from flliper.srt.mem_cache import l3_final_drain as fd

    monkeypatch.setattr(fd, "_PRE_DRAIN", [])
    monkeypatch.setitem(D._HOST_STOP, "registered", False)
    monkeypatch.setitem(D._HOST_STOP, "on", False)
    assert D._register_host_stop_flag() and D._note_host_stopping in fd._PRE_DRAIN
    fd.run_pre_drain(0.0)
    assert D._HOST_STOP["on"] is True
    assert "_register_host_stop_flag()" in inspect.getsource(D)


def test_near_oom_death_keeps_the_record_list_bounded(host_ledger):
    led, path, lines = host_ledger
    fvl.update_card("formX", 2, lambda ent: ent.setdefault("boots", []).extend({"boot": f"b{i}"} for i in range(fvl.KEEP_RECORDS)), path)
    fvl.near_oom_death(2, 161.0, "peer card 2 died")
    boots = _ent(path, 2)["boots"]
    assert len(boots) == fvl.KEEP_RECORDS and boots[-1]["boot"] == "230be" and boots[-1]["oom"] is True
