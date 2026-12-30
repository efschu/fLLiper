# SPDX-License-Identifier: Apache-2.0
"""formhp-handback-pending-1202 (477): the hand-back tick gives nothing back in front of a decided pass that has not run.

Device, three times on 02.12. (Z1E96, Z1E97, Z1E98 00f5a29a90): a second request (7-10k tokens) waited at the gate
of a PF2b episode and was seated with the episode's 47-row tail -- the queue empty, nothing chunked. "pass_start consumer=chunk-room
need=6354(measured) rows=7104 ... grant room 12587->6912", then the tick: "pass_end next_admitted=0 ... zurück 12587 MiB grund=kein zugelassener
nächster Pass (kein Prefill wartet): alles zurück", "host expert slots give 284 MiB (was 12586) for a 0-row chunk ... card free 13116 MiB pays
12302 of 12586 MiB ... general cache left 0 MiB"; the forward of 7061 rows: "VRAMLEDGER OOM ... tried 28 MiB with 25 MiB free ... open
scopes={chunk room lent (held) 284, prefill chunk (FORMHP-CHUNK-FIT need) 243}", the scheduler's exception, every rank down.

"No prefill waits" was wrong: the prefill was in hand. Kept as they are: the decode gate's force (that pass will not run), the expiry of a pending
decision (a decode started / the brake), the tick behind the forward. Mutants: the switch off = the device's give-back; a pass that ran still
holding; the gate's force ignored. CPU only (the tick world of test_formhp_return_after_pass_1111).
Fremdprojekte: none."""
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

import test_formhp_return_after_pass_1111 as RA  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402

_clean = RA._clean                      # the tick world's own setup / teardown (household armed, chain state, the cached switch)


@pytest.fixture(autouse=True)
def _own(monkeypatch):
    monkeypatch.delenv(hooks.HANDBACK_PEND_ENV, raising=False)
    hooks.HANDBACK_PEND.update(held=0)
    yield
    hooks.HANDBACK_PEND.update(held=0)


def device_world(monkeypatch, pend=16384, launch=0, queue=()):
    """The second request and the episode's tail are seated: the queue is empty, nothing is chunked, the pass is decided and has not run."""
    s, ex, fit, h = RA._world(monkeypatch, chunked=False, n_short=0)
    s.waiting_queue = list(queue)
    if pend is not None:
        fit._pend = int(pend)
    fit._launch_rows = int(launch)
    return s, ex, fit, h


# ---- the device's case ----------------------------------------------------------------------------------------------------------------------------------------
def check_nothing_goes_back_in_front_of_the_decided_pass(monkeypatch):
    s, ex, fit, _h = device_world(monkeypatch)
    did = hooks.handback_tick(s, ex)
    assert did == "held: a decided pass has not run", did
    assert fit.rooms == [] and ex.starts == [], (fit.rooms, ex.starts)           # no room(cap, 0), no "prefill-done" hand-back
    assert hooks.HANDBACK_PEND["held"] == 1


def test_477_a_decided_pass_that_has_not_run_holds_its_room(monkeypatch):
    check_nothing_goes_back_in_front_of_the_decided_pass(monkeypatch)


def test_mutant_477_the_switch_off_is_the_give_back_of_the_device(monkeypatch):
    monkeypatch.setenv(hooks.HANDBACK_PEND_ENV, "0")
    s, ex, fit, _h = device_world(monkeypatch)
    hooks.handback_tick(s, ex)
    assert fit.rooms and fit.rooms[-1][1] == 0, fit.rooms                        # "host expert slots give 284 MiB (was 12586) for a 0-row chunk"
    with pytest.raises(AssertionError):
        check_nothing_goes_back_in_front_of_the_decided_pass(monkeypatch)


def test_477_the_extend_in_flight_holds_too(monkeypatch):
    s, ex, fit, _h = device_world(monkeypatch, pend=None, launch=7104)
    assert hooks.handback_tick(s, ex) == "held: a decided pass has not run" and fit.rooms == []


# ---- what stays ---------------------------------------------------------------------------------------------------------------------------------------------
def check_the_tick_behind_the_forward_gives_back(monkeypatch):
    s, ex, fit, _h = device_world(monkeypatch, pend=None, launch=0)             # the pass ran: nothing decided, nothing in flight
    did = hooks.handback_tick(s, ex)
    assert did != "held: a decided pass has not run"
    assert fit.rooms and fit.rooms[-1][1] == 0 and hooks.HANDBACK_PEND["held"] == 0


def test_477_the_tick_behind_the_forward_gives_back_as_before(monkeypatch):
    check_the_tick_behind_the_forward_gives_back(monkeypatch)


def test_mutant_477_a_pass_that_ran_still_holding_is_red(monkeypatch):
    monkeypatch.setattr(hooks, "_pending_pass_holds", lambda _fit: True)
    with pytest.raises(AssertionError):
        check_the_tick_behind_the_forward_gives_back(monkeypatch)


def check_the_decode_gates_force_is_not_held(monkeypatch):
    s, ex, fit, _h = device_world(monkeypatch)
    hooks._HAUS_EV["force"] = True                                               # the decode gate is about to launch a decode batch: that pass will not run
    try:
        did = hooks.handback_tick(s, ex)
    finally:
        hooks._HAUS_EV["force"] = False
    assert did != "held: a decided pass has not run" and hooks.HANDBACK_PEND["held"] == 0


def test_477_the_decode_gates_force_goes_on_to_the_household(monkeypatch):
    check_the_decode_gates_force_is_not_held(monkeypatch)


def test_mutant_477_the_gates_force_ignored_is_red(monkeypatch):
    real = hooks._pending_pass_holds

    def blind(_fit):
        was, hooks._HAUS_EV["force"] = hooks._HAUS_EV.get("force"), False
        try:
            return real(_fit)
        finally:
            hooks._HAUS_EV["force"] = was

    monkeypatch.setattr(hooks, "_pending_pass_holds", blind)
    with pytest.raises(AssertionError):
        check_the_decode_gates_force_is_not_held(monkeypatch)


def test_477_without_a_lent_room_there_is_nothing_to_hold(monkeypatch):
    s, ex, fit, _h = device_world(monkeypatch)
    ex.transient = 0
    assert hooks.handback_tick(s, ex) != "held: a decided pass has not run" and hooks.HANDBACK_PEND["held"] == 0


def test_477_an_expired_decision_does_not_hold(monkeypatch):
    s, ex, fit, _h = device_world(monkeypatch)
    fit.pend_live = lambda: False                                                # ChunkFit.pend_live: a decode started after the decision / the brake
    assert hooks.handback_tick(s, ex) != "held: a decided pass has not run"
    fit.pend_live = lambda: True
    assert hooks.handback_tick(s, ex) == "held: a decided pass has not run"


# ---- ChunkFit.pend_live: the rules of the price floor --------------------------------------------------------------------------------------------------------
def test_477_pend_live_follows_the_rules_of_the_price_floor(monkeypatch):
    fit = cf.ChunkFit(16384, 64)
    now = [1000.0]
    fit.clock = lambda: now[0]
    fit._pend, fit._pend_t, fit._pend_dseq = None, None, None
    assert fit.pend_live() is False
    fit._pend, fit._pend_t, fit._pend_dseq = 16384, now[0], int(cf.DECODE_SEQ[0])
    assert fit.pend_live() is True
    now[0] += float(cf.PENDING_BRAKE_S) + 1.0
    assert fit.pend_live() is False                                              # the brake: an ancient decision holds nothing
    now[0] = 1000.0
    monkeypatch.setattr(cf, "pend_expiry_on", lambda: True)
    fit._pend_dseq = int(cf.DECODE_SEQ[0]) - 1
    assert fit.pend_live() is False                                              # a decode started after the decision
    fit._pend = 0
    assert fit.pend_live() is False
    assert cf.ChunkFit.pend_live(types.SimpleNamespace()) is False               # never raises
