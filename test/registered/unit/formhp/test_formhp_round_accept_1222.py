# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222: the card gives a decode round up -- its tokens must not be used.

The host launches one round ahead. The abort word of the captured window was read at a launch only, and only when the LAST launched round's copy was complete: never,
while a decode runs. Pinned here, on the real state mirror and the real result path of the scheduler, with a card that is always one round behind:
* the round's own result: the verdict is raised by name behind the wait for the result and before a token is looked at;
* the next launch names it too (no result in between);
* a router id outside the map goes the same way; the warm-up's dry word is no verdict; no Form B host: nothing happens;
* mutant: without the look at the mirror the launches go on and the tokens are taken over (what happened: up to 3208 rounds in a row).
"""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_graph_window as gw  # noqa: E402
from flliper.srt import formhp_round_accept as ra  # noqa: E402
from flliper.srt.layers.moe.formhp_tier_map import TierMapError  # noqa: E402
from flliper.srt.managers.scheduler_components import batch_result_processor as brp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

ABORT = 0x01_02_000000000038   # some abort word of a communication kernel (not the dry word)
L, E = 4, 16


class CardBehind:
    """The stats event of a card one round behind the host: at every launch the last round's copy is still out. ``synchronize`` = the card catches up."""

    def __init__(self):
        self.asked = 0

    def record(self):
        pass

    def query(self):
        self.asked += 1
        return False

    def synchronize(self):
        pass


@pytest.fixture
def g():
    """The real runtime object around the real mirror (its construction needs a whole host; the read path needs these parts)."""
    grt = gw.FormhpGraphRuntime.__new__(gw.FormhpGraphRuntime)
    grt.state = gw.GraphState("cpu")
    grt.stats = gw.GraphStats(L, E, grt.state, heat=True)
    grt.stats._event = CardBehind()
    grt.rt = types.SimpleNamespace(exchange=types.SimpleNamespace(liveness=None), tier_map=types.SimpleNamespace(num_experts=E), _cursor=types.SimpleNamespace(round=7),
                                   collector=None, observe=None, swap_bytes_source=None, overflow_threshold=0)
    grt.errors, grt._door_late_seen = [], 0
    ra.install(grt)
    yield grt
    ra.install(None)


def _card_finishes_round(g, abort=0, err=0):
    """What the card does behind a round's graph: its words into the mirror, then the round's result."""
    g.state.d_state[gw.ST_ABORT] = abort
    g.stats.err[0] = err
    g.stats.snapshot_async()


def _result(g, **kw):
    done = []
    ev = types.SimpleNamespace(synchronize=lambda: (done.append(1), _card_finishes_round(g, **kw)))
    return types.SimpleNamespace(copy_done=ev, routed_experts_output=None, indexer_topk_output=None, logits_output=None, next_token_ids=[1, 2], can_run_cuda_graph=True), done


class Taken(Exception):
    pass


def _take_over(result):
    """The scheduler's real result path up to the first look at the tokens."""
    def tokens(**kw):
        raise Taken

    cls = next(c for c in vars(brp).values() if isinstance(c, type) and "process_batch_result_decode" in vars(c))
    me = types.SimpleNamespace(record_decode_progress=lambda: None, _is_weightless_worker=lambda: False, _is_form_a_worker=lambda: False, _normalize_decode_outputs=tokens)
    cls.process_batch_result_decode(me, types.SimpleNamespace(), result)


def test_the_tokens_of_a_round_the_card_gave_up_are_not_used(g):
    for _ in range(5):                                       # healthy rounds: the tokens are taken
        res, done = _result(g)
        with pytest.raises(Taken):
            _take_over(res)
        assert done == [1]
        assert g.drain() is None                             # the launches in between: the copy is never complete
    res, done = _result(g, abort=ABORT)
    with pytest.raises(gw.FormhpGraphWindowAborted, match="the round's output is invalid"):
        _take_over(res)
    assert done == [1] and len(g.errors) == 1                # behind the wait for the result, before a token


def test_the_next_launch_names_it_too(g):
    _card_finishes_round(g)
    assert g.drain() is None
    _card_finishes_round(g, abort=ABORT)
    with pytest.raises(gw.FormhpGraphWindowAborted):
        g.drain()
    with pytest.raises(gw.FormhpGraphWindowAborted):         # a verdict that was read once stays one
        g.accept_round()


def test_a_router_id_outside_the_map_goes_the_same_way(g):
    res, _ = _result(g, err=3)
    with pytest.raises(TierMapError, match="3 router id"):
        _take_over(res)


def test_the_dry_word_of_the_warm_up_is_no_verdict(g):
    g.state.arm_dry()
    g.stats.snapshot_async()
    assert not g.stats.sticky()
    g.accept_round()
    assert g.drain() is None


def test_without_a_form_b_host_nothing_happens():
    ra.install(None)
    ra.accept(types.SimpleNamespace())


def test_mutant_without_the_look_at_the_mirror_the_wrong_tokens_go_out(g, monkeypatch):
    monkeypatch.setattr(gw.GraphStats, "sticky", lambda self: False)
    for _ in range(100):                                     # the card gave up in the first of them: nobody says a word
        res, _ = _result(g, abort=ABORT)
        with pytest.raises(Taken):
            _take_over(res)
        assert g.drain() is None
    assert not g.errors


def test_the_look_is_no_host_sync(g):
    """The launches ask on every round, also under the guard that forbids a host read of a tensor beside the graph."""
    from flliper.srt.formhp_graph_guard import HostSyncGuard

    _card_finishes_round(g)
    with HostSyncGuard() as guard:
        assert not g.stats.sticky()
        g.accept_round()
        assert g.drain() is None
    assert guard.violations == [], guard.summary()
    _card_finishes_round(g, abort=ABORT)                     # (the views follow the mirror)
    assert g.stats.sticky()


def test_the_runtime_installs_itself():
    src = open(gw.__file__).read()
    assert src.count("_ra.install(self)") == 1
