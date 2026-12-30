"""formhp-bs32-hf7d5-1112 (review A1 on the K1 open path): the chunk-only open question does not drive itself.

``set_seat_hold(hold)`` grows (victims leave over the room job: ``out_jobs`` rises), ``set_seat_hold(0)`` shrinks and starts a map-up (``MAPUP_STATS["done"]`` +1): both move ``_hold_sig_now``. If that
re-asked the question, the hold's own give-back would repeat the whole cycle (seconds of expert moves over PCIe beside the prefill) as long as the chunk is open. The open path remembers the chunk's
share (``_phys_beyond_mib``) and is asked again only when it FALLS."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_sitze2k_1111 as K  # noqa: E402
from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.srt import formhp_vram_ledger as VL  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean():
    FS._WARM.update(pending=False, over=False, peak=0)
    yield
    FS._WARM.update(pending=False, over=False, peak=0)
    FS.install(None)


def test_1_the_open_path_remembers_the_chunks_share(monkeypatch):
    rt, log, boss = K._world(3112.0, monkeypatch=monkeypatch)
    assert rt._hold_ask is True and rt._hold_chunk_beyond == pytest.approx(300.0)


def test_2_a_moved_signature_with_the_share_unchanged_asks_nothing(monkeypatch):
    rt, log, boss = K._world(3112.0, monkeypatch=monkeypatch)
    calls0, asks0 = len(rt.hold_ex.calls), rt._hold_asks
    for n in range(5):                                           # the hold's own give-back: out_jobs / map-up counter move, the chunk stays open
        rt.hold_sig = lambda n=n: ("out_jobs", n + 1, "mapup_done", n + 1)
        assert rt._hold_event_due() is False
        rt.tick(0)
    assert len(rt.hold_ex.calls) == calls0 and rt._hold_asks == asks0, "no new arena order, no new question"
    assert rt._hold_ask is True


def test_3_the_share_falling_asks_again_and_the_hold_comes(monkeypatch):
    rt, log, boss = K._world(3112.0, monkeypatch=monkeypatch)
    monkeypatch.setattr(VL, "open_need_beyond_room_mib", lambda: 80.0)      # the chunk shrank: 80 < 300 -> asked again; 3112 - 2112 = 1000 >= 912 + 80 passes
    rt.hold_sig = lambda: ("moved",)
    rt.tick(0)
    assert rt._hold_asks >= 1 and rt._hold_mib == pytest.approx(2112.0) and rt._hold_chunk_beyond is None


def test_4_a_share_that_stays_the_same_but_a_still_failing_try_keeps_the_new_figure(monkeypatch):
    rt, log, boss = K._world(3112.0, monkeypatch=monkeypatch)
    monkeypatch.setattr(VL, "open_need_beyond_room_mib", lambda: 250.0)      # fell, but 1000 < 912 + 250: the try fails on the chunk again -> remembered at 250
    rt.hold_sig = lambda: ("moved",)
    rt.tick(0)
    assert rt._hold_ask is True and rt._hold_chunk_beyond == pytest.approx(250.0)
    rt.hold_sig = lambda: ("moved again",)
    assert rt._hold_event_due() is False, "the same 250 again: not asked"


def test_5_mutant_no_memory_re_asks_on_every_moved_signature(monkeypatch):
    """MUTANT: the old path (no remembered share): a moved signature asks again. Test 2's assertions are red against it."""
    rt, log, boss = K._world(3112.0, monkeypatch=monkeypatch)
    rt._hold_chunk_beyond = None
    rt.hold_sig = lambda: ("out_jobs", 99)
    assert rt._hold_event_due() is True
