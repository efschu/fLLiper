# SPDX-License-Identifier: Apache-2.0
"""(453) three small corrections of 01.12.: two shared host allocations get a post of the host account; the memory ledger's window is closed
before a stage card's rows change; the forward-hang watchdog reads the PF2b stage pass's own beat.

Measured: host Shmem 57.8 GiB against the ring's booked 38.9 (swap mailbox 4.1, cold arena 6.3 without a line); Z1E77
"NEAR-OOM rank=1 card=1 phase=serve CUDA free at the peak -3365 MiB ... used=23845" on a card of 20 480 MiB at every episode's end;
Z1E77 five "FORWARD-HANG ... has not moved for 30.0s" inside two healthy passes of 245 760 rows."""

import inspect
import types

import pytest

from flliper.srt import formhp_host_konto as HK
from flliper.srt import formhp_peer_rows as PR
from flliper.srt import formhp_pf2b_exec as EX
from flliper.srt.managers.scheduler_components import invariant_checker as IC


def test_453_a_shared_allocation_is_noted_not_booked(monkeypatch):
    seen = []
    fake = types.SimpleNamespace(note_post=lambda post, n, why="": seen.append(("note", post, int(n), why)),
                                 book=lambda *a, **k: seen.append(("book",) + a))
    monkeypatch.setattr(HK, "konto", lambda: fake)
    monkeypatch.setattr(HK, "enabled", lambda: True)
    HK.note_shared("swap_mailbox", 4 << 30, "swap mailbox file created (host)")
    HK.note_shared("cold_arena_shared", 0, "nothing")                  # no bytes: no post
    assert seen == [("note", "swap_mailbox", 4 << 30, "swap mailbox file created (host)")]
    monkeypatch.setattr(HK, "enabled", lambda: False)
    HK.note_shared("swap_mailbox", 1 << 30)
    assert len(seen) == 1
    monkeypatch.setattr(HK, "enabled", lambda: True)
    monkeypatch.setattr(HK, "konto", lambda: (_ for _ in ()).throw(RuntimeError("no account")))
    HK.note_shared("swap_mailbox", 1 << 30)                            # a ledger never raises into the allocation


def test_453_the_two_creators_note_their_files():
    from flliper.srt.layers.moe import formhp_peer_cold as PC
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    assert 'note_shared("swap_mailbox", int(total)' in inspect.getsource(SC)
    assert 'note_shared("cold_arena_shared", int(layout["size"])' in inspect.getsource(PC)


def test_453_the_ledgers_window_closes_before_the_rows_change():
    src = inspect.getsource(PR)
    i = src.index("def execute(self, plan")
    body = src[i: i + 4000]
    assert body.index("close_window(") < body.index("if op in (OP_LEND, OP_LEND_ROOM):")


def _sched(ct=193):
    return types.SimpleNamespace(is_initializing=False, _engine_paused=False, pdflip_dormant=False, forward_ct=ct, _fwd_hang_sample=None,
                                 cur_batch_for_debug=types.SimpleNamespace(forward_mode=types.SimpleNamespace(name="EXTEND"), batch_size=lambda: 1),
                                 waiting_queue=[], running_batch=types.SimpleNamespace(reqs=[]), _pp_blocked_recv_since=None,
                                 _pp_blocked_recv_arm=None)


def test_453_a_forward_that_stamps_its_beat_is_no_hang(monkeypatch):
    monkeypatch.setattr(IC, "_admission_wedge_threshold", lambda: 0.0)
    beat = [None]
    monkeypatch.setattr(IC, "_pf2b_pass_beat", lambda: beat[0])
    s = _sched()
    assert IC.check_forward_hang_once(s, now=100.0) == (False, "forward counter moved")
    beat[0] = 128.0                                                    # a block of the stage pass 3 s before the look
    hang, why = IC.check_forward_hang_once(s, now=131.0)
    assert hang is False and "inside a PF2b stage pass whose last checkpoint is 3.0s old" in why
    assert s._fwd_hang_sample == (193, 128.0)                          # the clock restarts at the beat
    hang, why = IC.check_forward_hang_once(s, now=150.0)               # 22 s behind the last beat: below the bound
    assert hang is False and "below the bound" in why
    hang, why = IC.check_forward_hang_once(s, now=159.0)               # the pass stands: 31 s behind its last beat
    assert hang is True and "has not moved for 31.0s" in why


def test_453_without_a_beat_it_is_the_hang_of_before(monkeypatch):
    monkeypatch.setattr(IC, "_admission_wedge_threshold", lambda: 0.0)
    monkeypatch.setattr(IC, "_pf2b_pass_beat", lambda: None)
    s = _sched()
    IC.check_forward_hang_once(s, now=100.0)
    assert IC.check_forward_hang_once(s, now=131.0)[0] is True
    monkeypatch.setattr(IC, "_pf2b_pass_beat", lambda: 90.0)           # a beat OLDER than the frozen counter's first sighting: an earlier pass
    s2 = _sched()
    IC.check_forward_hang_once(s2, now=100.0)
    assert IC.check_forward_hang_once(s2, now=131.0)[0] is True
    monkeypatch.setattr(IC, "_pf2b_pass_beat", lambda: 500.0)          # a beat from the future (another clock): never trusted
    s3 = _sched()
    IC.check_forward_hang_once(s3, now=100.0)
    assert IC.check_forward_hang_once(s3, now=131.0)[0] is True


def test_453_the_pass_stamps_the_beat_at_its_checkpoints(monkeypatch):
    monkeypatch.setattr(EX.time, "monotonic", lambda: 4711.5)
    EX.PASS_BEAT[0] = 0.0
    pr = types.SimpleNamespace(run=types.SimpleNamespace(stage_failed=None, episode=3))
    EX._PassRunner._failed_check(pr)
    assert EX.PASS_BEAT[0] == 4711.5
    assert IC._pf2b_pass_beat() == 4711.5
    EX.PASS_BEAT[0] = 0.0
    assert IC._pf2b_pass_beat() is None                                # no pass ran: no beat
