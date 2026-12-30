# SPDX-License-Identifier: Apache-2.0
"""formhp-fillstop-claim-1126 (243): a stopped fill releases the hand-back's channel claim its refused land had set.

WIEDERKEHREND (the class of formhp-buffer-swap-1119 7.2: the hand-back's claim standing until its bound). Z1D45 (4920583b35), the first 206k
request behind a 125k one: " FORMHP-KVELASTIC fill stopped by a pending KV grow: 1410 of 1410 expert(s) issued in 38 tick(s) ..., nothing flipped",
" FORMHP-LENDACK PF2B-OWN-SWITCH #1: the commit of job 1861 goes out under the episode's own hold (6108 ms old, net 54 s)", "RELOC-EV job=1861
kind=ring mode=chain moves=23 wall_ms=6476.5 work_ms=5.1 ... top=gate_lendack_commit:6074", "episode=7 PREP phases ms: plan 22 | book 4 | swap 8251" (the
episodes beside it: swap 121-215 ms) -- the fill's land had claimed the channel "until this land asks again"; stopped, it never asked."""

import importlib.util
import logging
import os
import threading
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_lendack as LA  # noqa: E402


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_fsc_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KV = _sibling("test_formhp_kv_elastic_1026")


class _Lane:
    cuda = False

    def record(self):
        return None

    def order_after(self, ev):
        pass


@pytest.fixture
def world(monkeypatch):
    for k in ("FLLIPER_FORMHP_FILL_STOP_CLAIM_RELEASE", "FLLIPER_FORMHP_HANDBACK_CLAIM_CHANNEL", LA.ENV, LA.BOUND_ENV):
        monkeypatch.delenv(k, raising=False)
    LA.reset_for_tests()
    w = KV._world()
    ex = w.ex
    drv = types.SimpleNamespace(room_wanted=0.0, job=None, skips={}, _idle=False)
    ex.lendack_drv = drv
    yield ex, drv
    LA.reset_for_tests()


def _stopped_job(ex):
    fin = threading.Event()
    fin.set()
    ex._fill_job = {"thread": None, "finished": fin, "stop": threading.Event(), "lane": _Lane(), "ev": None, "batches": [], "pos": 0, "n_cells": 1410,
                    "ticks": 38, "issue_ms": 0.0, "error": None}


def test_243_the_stopped_fill_s_claim_ends_with_it(world, caplog):
    ex, drv = world
    LA.want(drv, who="handback")                           # _fill_step: the land was refused for the channel
    assert drv.room_wanted > 0.0 and LA.defer(drv, "commit", types.SimpleNamespace(room=None, moves=())) is True
    _stopped_job(ex)
    caplog.set_level(logging.INFO, logger=ke.logger.name)
    assert ex._fill_settle("a pending KV grow") is None
    assert "handback" not in LA._wants(drv) and drv.room_wanted == 0.0
    assert ex.counters["fill_stop_claim_released"] == 1 and ex.counters["fill_stopped"] == 1
    assert LA.defer(drv, "commit", types.SimpleNamespace(room=None, moves=())) is False     # before: True for the claim's whole 8 s bound
    msg = [r.getMessage() for r in caplog.records if "fill stopped by a pending KV grow" in r.getMessage()]
    assert len(msg) == 1 and "the land's channel claim ends with it (claim_released=1)" in msg[0]


def test_243_no_claim_no_word_and_a_room_s_wish_stays(world, caplog):
    ex, drv = world
    LA.want(drv, who="room")                               # a refused chunk room: its own consumer, its own end
    _stopped_job(ex)
    caplog.set_level(logging.INFO, logger=ke.logger.name)
    assert ex._fill_settle("a pending KV grow") is None
    assert "room" in LA._wants(drv) and drv.room_wanted > 0.0
    assert ex.counters.get("fill_stop_claim_released", 0) == 0
    msg = [r.getMessage() for r in caplog.records if "fill stopped by" in r.getMessage()]
    assert len(msg) == 1 and "claim" not in msg[0]         # the line of before, byte for byte


def test_243_switch_off_the_claim_stands_until_its_bound(world, monkeypatch):
    ex, drv = world
    monkeypatch.setenv("FLLIPER_FORMHP_FILL_STOP_CLAIM_RELEASE", "0")
    LA.want(drv, who="handback")
    _stopped_job(ex)
    assert ex._fill_settle("a pending KV grow") is None
    assert "handback" in LA._wants(drv) and drv.room_wanted > 0.0
    assert ex.counters.get("fill_stop_claim_released", 0) == 0


def test_243_a_fill_that_is_only_asked_to_stop_keeps_the_claim(world):
    """The non-blocking settle of a batch still running: the job stays (stopped, finished at the next tick) -- nothing ended yet."""
    ex, drv = world
    LA.want(drv, who="handback")
    fin = threading.Event()                                # not set: the thread is in its batch
    th = types.SimpleNamespace(is_alive=lambda: True)
    ex._fill_job = {"thread": th, "finished": fin, "stop": threading.Event(), "lane": _Lane(), "ev": None, "batches": [], "pos": 0, "n_cells": 0, "ticks": 0,
                    "issue_ms": 0.0, "error": None}
    why = ex._fill_settle("a pending KV grow")
    assert why is not None and "the fill thread is finishing a batch" in why
    assert "handback" in LA._wants(drv) and ex.counters.get("fill_stop_claim_released", 0) == 0
    ex._fill_job = None
