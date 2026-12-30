# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-postdecode-1122 (46): no decode round starts while the partner cards still hold the layers a PF2b episode lent them.

Z1B65 (13c3a3a589, 22.11.): the first episode that ever ended WITH the prompt (3 stage passes; before, a pass of today's path followed
and formhp_pf2b_exec._lb_guard waited for the cards). The rows were put back, the END went out, and the decode RUN started 3 s later with the ROWS RETURN
still unanswered -- the RUN's gate (formhp_df_run offer / switch) read ``formhp_pf2b_lbswap.OUT`` only, not ``RETURNING`` (the guard of (38)). 95 ms after
the hand-back gate closed the 5090 raised 448 x Xid 13 "Graphics SM Warp Exception ... MMU Fault" + Xid 31; the host died in its next CUDA call.

Pinned here, CPU only: offer and switch call ensure_back for OUT **or** RETURNING and for neither when both are empty; the diagnosis switch
(python rounds for N seconds after an episode's end) is off by default, refuses by name inside its window, and syncs once per episode.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import sys
import time
import types

import pytest

from flliper.srt.speculative import formhp_df_run as DR

LB = "flliper.srt.formhp_pf2b_lbswap"


class _Hit(Exception):
    pass


def _fake_lb(out, returning):
    calls = []

    def ensure_back(why):
        calls.append(why)
        raise _Hit(why)

    m = types.SimpleNamespace(OUT=list(out), RETURNING=list(returning), ensure_back=ensure_back)
    return m, calls


def _gate_owner():
    return next(c for c in vars(DR).values() if isinstance(c, type) and "offer" in vars(c) and "switch" in vars(c))


@pytest.mark.parametrize("out,returning,hit", [([1], [], True), ([], [1], True), ([1], [1], True), ([], [], False)])
def test_offer_and_switch_wait_for_rows_out_and_for_lent_layers_not_yet_returned(monkeypatch, out, returning, hit):
    cls = _gate_owner()
    m, calls = _fake_lb(out, returning)
    monkeypatch.setitem(sys.modules, LB, m)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_POST_PYROUNDS_S", raising=False)
    me = types.SimpleNamespace(disabled="test: the gate ends here", w=None, counts={}, _said=set(), _no=lambda by, detail="": by)
    for fn, args in ((cls.offer, (object(),)), (cls.switch, (object(), ()))):
        if hit:
            with pytest.raises(_Hit):
                fn(me, *args)
        else:
            try:
                fn(me, *args)                                              # past the gate: whatever the body does with this stand-in is not under test
            except _Hit:
                raise
            except Exception:  # noqa: BLE001
                pass
    assert len(calls) == (2 if hit else 0) and all(c == "a decode batch" for c in calls)


def test_the_gate_reads_returning_in_the_source():
    import inspect

    cls = _gate_owner()
    for fn in (cls.offer, cls.switch):
        src = inspect.getsource(fn)
        assert "_lb.OUT or getattr(_lb, \"RETURNING\", None)" in src, fn.__name__


def test_the_python_round_window_is_a_diagnosis_switch_off_by_default(monkeypatch, caplog):
    import logging

    X = "flliper.srt.formhp_pf2b_exec"
    fake = types.SimpleNamespace(LAST_EPISODE_END=[0.0])
    monkeypatch.setitem(sys.modules, X, fake)
    monkeypatch.setattr(DR.torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_POST_PYROUNDS_S", raising=False)
    fake.LAST_EPISODE_END[0] = time.monotonic()
    assert DR._pf2b_post_episode() == ""                                   # OFF by default: the RUN is offered as always
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_POST_PYROUNDS_S", "30")
    fake.LAST_EPISODE_END[0] = 0.0
    assert DR._pf2b_post_episode() == ""                                   # no episode yet
    fake.LAST_EPISODE_END[0] = time.monotonic() - 31.0
    assert DR._pf2b_post_episode() == ""                                   # the window is over
    fake.LAST_EPISODE_END[0] = time.monotonic() - 1.0
    with caplog.at_level(logging.INFO):
        assert DR._pf2b_post_episode() == "pf2b_post_episode"
        assert DR._pf2b_post_episode() == "pf2b_post_episode"
    said = [r.getMessage() for r in caplog.records if "PF2B-POST-EPISODE SYNC ok" in r.getMessage()]
    assert len(said) == 1                                                  # one sync per episode
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_POST_PYROUNDS_S", "nonsense")
    assert DR._pf2b_post_episode() == ""                                   # a diagnosis never changes the path by an error


def test_48_the_rooms_chain_end_does_not_end_the_episode(monkeypatch):
    """formhp-pf2b-lastchunk-1122 (48): Z1B67 -- the room's early hand-back at the LAST chunk fired the prefill-chain end before that chunk's forward; the
    listener of formhp_pf2b_lbswap put the episode's rows back, the episode ended after one pass and today's path ran the last chunk into an OOM. The
    listener is off by default (the pass guard, the decode-batch gate and request_end stand); FLLIPER_FORMHP_PF2B_LB_CHAIN_LISTEN=1 registers it again."""
    from flliper.srt import formhp_chunk_fit as CF
    from flliper.srt import formhp_pf2b_lbswap as LS

    added = []
    monkeypatch.setattr(CF, "add_chain_end_listener", lambda fn: added.append(fn))
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_LB_CHAIN_LISTEN", raising=False)
    monkeypatch.setattr(LS, "_LISTEN", [False])
    assert LS.chain_listen_on() is False
    LS._listen()
    assert added == [] and LS._LISTEN[0] is True                           # asked once, nothing registered
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_LB_CHAIN_LISTEN", "1")
    monkeypatch.setattr(LS, "_LISTEN", [False])
    LS._listen()
    assert len(added) == 1


def test_49_the_short_test_switch_caps_todays_passes_only_while_an_episode_is_not_ready(monkeypatch):
    """formhp-pf2b-kurztest-1122 (49): FLLIPER_FORMHP_PF2B_TEST_PREP_ROWS caps a pass of today's path while a forced test episode can still come or is
    being prepared; OFF by default, 0 when the episode is READY (its pass takes the full width) and when no forced episode is left."""
    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt import formhp_pf2b_gate as G

    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_TEST_PREP_ROWS", raising=False)
    monkeypatch.setitem(EX._EX, "ex", None)
    monkeypatch.setattr(G, "force_left", lambda: 3)
    assert EX.test_prep_rows() == 0                                        # OFF by default
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_TEST_PREP_ROWS", "128")
    assert EX.test_prep_rows() == 128                                      # a forced episode can still come
    monkeypatch.setattr(G, "force_left", lambda: 0)
    assert EX.test_prep_rows() == 0                                        # none left: today's path as always
    run = types.SimpleNamespace(phase="lendopen")
    monkeypatch.setitem(EX._EX, "ex", types.SimpleNamespace(run=run))
    assert EX.test_prep_rows() == 128                                      # being prepared: small passes
    run.phase = "ready"
    assert EX.test_prep_rows() == 0                                        # READY: the stage pass takes the full width
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_TEST_PREP_ROWS", "nonsense")
    assert EX.test_prep_rows() == 0

    import inspect

    from flliper.srt import formhp_scheduler_hooks as SH

    src = inspect.getsource(SH)
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_TEST_PREP_ROWS", "128")
    run.phase = "lendopen"
    warm = types.SimpleNamespace(waiting_queue=[types.SimpleNamespace(rid="formhp-cxxwarm-rec-grow-0-2")], chunked_req=None)
    real = types.SimpleNamespace(waiting_queue=[], chunked_req=types.SimpleNamespace(rid="960b1e54e60e42be"))
    assert EX.test_prep_rows(warm) == 0 and EX.test_prep_rows(real) == 128      # a boot warm-up request keeps its own widths
    # (49c) the rows a pass takes: the decided width down to the hold point, a crawl from there, the full width once READY / when off
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_TEST_HOLD_REST", raising=False)
    assert EX.test_pass_rows(real, 16064, 20000, 64) == 15904             # 20000 - 4096: never past the hold point
    assert EX.test_pass_rows(real, 16064, 60000, 64) == 16064             # far from the end: as decided
    assert EX.test_pass_rows(real, 16064, 4096, 64) == 128                # at the hold point: crawl
    assert EX.test_pass_rows(real, 16064, 300, 64) == 128
    assert EX.test_pass_rows(warm, 16064, 3000, 64) == 16064              # a warm-up request: untouched
    assert EX.test_pass_rows(real, 16064, None, 64) == 16064
    run.phase = "ready"
    assert EX.test_pass_rows(real, 16064, 3000, 64) == 16064              # READY: the stage pass takes what is left
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_TEST_PREP_ROWS", raising=False)
    assert EX.test_pass_rows(real, 16064, 3000, 64) == 16064              # OFF
    assert "_pf2b_x.test_pass_rows(self, int(chunked_prefill_size), _first_rem, int(self.page_size))" in src and "fit.cap = max(" not in src
